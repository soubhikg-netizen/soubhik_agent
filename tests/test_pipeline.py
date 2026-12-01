"""Unit tests for the 6-stage Google ADK blog pipeline, outline approval, search chat & exports."""

from __future__ import annotations

import unittest

from blog_agent.config import AppConfig
from blog_agent.pipeline import (
    BlogAgentEngine,
    export_session_html,
    export_session_markdown,
)
from blog_agent.storage import BlogStorage


class TestBlogAgentPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.store = BlogStorage(":memory:")
        self.config = AppConfig(default_provider="demo")
        self.engine = BlogAgentEngine(storage=self.store, config=self.config)

    def tearDown(self) -> None:
        self.store.close()

    def test_full_autopilot_adk_pipeline_persists_all_6_stages_and_grounding(self) -> None:
        session = self.store.create_session(
            topic="Designing Reliable Multi-Agent Workflows",
            audience="Principal Engineers",
            blog_type="Technical Deep-Dive",
            target_words=1100,
            keywords="multi-agent, reliability, evals",
            pause_for_outline=False,
        )
        final = self.engine.run_pipeline(session["id"])

        self.assertEqual(final["status"], "completed")
        self.assertGreaterEqual(final["quality_score"], 85)
        self.assertEqual(len(final["drafts"]), 2)  # v1 writer + v2 polished editor
        self.assertEqual(len(final["agent_runs"]), 6)
        stages = [r["stage"] for r in final["agent_runs"]]
        self.assertEqual(
            stages, ["research", "strategist", "architect", "writer", "critic", "editor"]
        )

        # Verify Google Search grounding persisted
        self.assertIsNotNone(final["research"])
        self.assertGreaterEqual(len(final["research"]["search_queries"]), 1)
        self.assertGreaterEqual(len(final["research"]["sources"]), 1)
        self.assertGreaterEqual(len(final["adk_events"]), 6)

        latest = final["latest_draft"]
        self.assertIn("meta_title", latest["seo"])
        self.assertIn("linkedin_post", latest["social"])
        self.assertIn("dimensions", latest["quality"])
        self.assertGreaterEqual(len(final["messages"]), 7)

    def test_outline_checkpoint_and_resume(self) -> None:
        session = self.store.create_session(
            topic="Cloud FinOps Without Slowing Engineering",
            pause_for_outline=True,
        )
        paused = self.engine.run_pipeline(session["id"])
        self.assertEqual(paused["status"], "awaiting_outline")
        self.assertIsNotNone(paused["research"])
        self.assertIsNotNone(paused["outline"])
        self.assertEqual(len(paused["drafts"]), 0)

        resumed = self.engine.run_pipeline(
            session["id"],
            resume_from_outline=True,
            outline_feedback="Include concrete unit-economics KPIs",
        )
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(len(resumed["drafts"]), 2)
        self.assertTrue(
            any("Nuances" in s.get("heading", "") for s in resumed["outline"]["sections"])
        )

    def test_interactive_chat_refinement_with_google_search_creates_new_version(self) -> None:
        session = self.store.create_session(topic="Executive Storytelling with Data")
        self.engine.run_pipeline(session["id"])

        result = self.engine.chat_refine(
            session["id"],
            "Search for the latest 2026 benchmarks and add them",
            force_search=True,
        )
        self.assertTrue(result["used_google_search"])
        self.assertGreaterEqual(len(result["grounding"]["sources"]), 1)
        self.assertIsNotNone(result["draft"])
        self.assertEqual(result["draft"]["version"], 3)
        self.assertIn("Google Search Grounded", result["draft"]["markdown_content"])

        updated = self.store.get_session(session["id"])
        assert updated is not None
        self.assertEqual(len(updated["drafts"]), 3)
        self.assertEqual(updated["messages"][-2]["role"], "user")
        self.assertEqual(updated["messages"][-1]["role"], "assistant")

    def test_exports_markdown_and_html_include_grounded_references(self) -> None:
        session = self.store.create_session(topic="Zero-Trust Cloud Networking")
        final = self.engine.run_pipeline(session["id"])

        md_name, md_content = export_session_markdown(final)
        self.assertTrue(md_name.endswith(".md"))
        self.assertTrue(md_content.startswith("---\n"))
        self.assertIn("grounded_sources:", md_content)
        self.assertIn("## References & Grounded Sources", md_content)

        html_name, html_content = export_session_html(final)
        self.assertTrue(html_name.endswith(".html"))
        self.assertIn("<!DOCTYPE html>", html_content)
        self.assertIn("<article>", html_content)


if __name__ == "__main__":
    unittest.main()
