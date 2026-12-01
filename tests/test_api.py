"""End-to-end HTTP API integration tests against an ephemeral live server."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from blog_agent.config import AppConfig
from blog_agent.server import create_server


class TestBlogAgentAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        cfg = AppConfig(
            host="127.0.0.1",
            port=0,  # OS assigns an ephemeral port
            db_path=Path(self._tmpdir.name) / "test.db",
            default_provider="demo",
        )
        self.server = create_server(cfg)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.storage.close()
        self._tmpdir.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_health_and_frontend_served(self) -> None:
        status, data = self._req("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["framework"], "google-adk")
        self.assertTrue(data["google_search_tool"])

        with urllib.request.urlopen(f"{self.base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("BlogCraft Studio", html)

    def test_end_to_end_session_generation_chat_manual_edit_and_export(self) -> None:
        status, created = self._req(
            "POST",
            "/api/sessions",
            {
                "topic": "Automated Blog Pipelines for Technical Teams",
                "audience": "Engineering Managers",
                "target_words": 900,
                "auto_start": True,
            },
        )
        self.assertEqual(status, 201)
        sid = created["session"]["id"]

        # Wait for background pipeline to finish
        deadline = time.time() + 10.0
        session = None
        while time.time() < deadline:
            _, resp = self._req("GET", f"/api/sessions/{sid}")
            session = resp["session"]
            if session["status"] == "completed":
                break
            time.sleep(0.1)

        assert session is not None
        self.assertEqual(session["status"], "completed")
        self.assertEqual(len(session["drafts"]), 2)

        # Interactive chat refinement with Google Search grounding
        c_status, chat_res = self._req(
            "POST",
            f"/api/sessions/{sid}/chat",
            {"message": "Add latest 2026 benchmarks", "use_search": True},
        )
        self.assertEqual(c_status, 200)
        self.assertTrue(chat_res["used_google_search"])
        self.assertEqual(chat_res["draft"]["version"], 3)

        # Manual draft save
        m_status, manual_res = self._req(
            "POST",
            f"/api/sessions/{sid}/drafts",
            {
                "title": "Custom Edited Title",
                "markdown_content": "# Custom Edited Title\n\nManually polished paragraph.",
                "change_summary": "Author manual polish",
            },
        )
        self.assertEqual(m_status, 201)
        self.assertEqual(manual_res["draft"]["version"], 4)

        # Re-audit quality
        a_status, audit_res = self._req("POST", f"/api/sessions/{sid}/audit", {})
        self.assertEqual(a_status, 200)
        self.assertIn("overall_score", audit_res["critique"])

        # Export JSON archive
        with urllib.request.urlopen(
            f"{self.base_url}/api/sessions/{sid}/export?format=json", timeout=5
        ) as resp:
            archive = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(archive["id"], sid)
            self.assertGreaterEqual(len(archive["drafts"]), 4)
            self.assertGreaterEqual(len(archive["messages"]), 8)

    def test_batch_production_queue(self) -> None:
        status, res = self._req(
            "POST",
            "/api/batches",
            {
                "name": "Weekly Series",
                "topics": ["Topic One: AI Governance", "Topic Two: Cloud Observability"],
                "audience": "CTOs",
                "target_words": 800,
            },
        )
        self.assertEqual(status, 201)
        batch_id = res["batch"]["id"]

        deadline = time.time() + 12.0
        batch = None
        while time.time() < deadline:
            _, data = self._req("GET", "/api/batches")
            batch = next((b for b in data["batches"] if b["id"] == batch_id), None)
            if batch and batch["status"] == "completed":
                break
            time.sleep(0.15)

        assert batch is not None
        self.assertEqual(batch["status"], "completed")
        self.assertEqual(batch["completed_items"], 2)


if __name__ == "__main__":
    unittest.main()
