"""Unit tests for SQLite persistence layer."""

from __future__ import annotations

import unittest

from blog_agent.storage import BlogStorage


class TestBlogStorage(unittest.TestCase):
    def setUp(self) -> None:
        self.store = BlogStorage(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_default_voice_profiles_seeded(self) -> None:
        profiles = self.store.list_voice_profiles()
        self.assertGreaterEqual(len(profiles), 4)
        ids = {p["id"] for p in profiles}
        self.assertIn("executive-thought-leader", ids)
        self.assertIn("technical-architect", ids)

    def test_custom_voice_profile_crud(self) -> None:
        created = self.store.create_voice_profile(
            name="Founder Memo",
            description="Short crisp memos",
            guidelines="Write in bulleted executive memos.",
        )
        self.assertEqual(created["name"], "Founder Memo")
        self.assertEqual(created["is_default"], 0)
        self.assertTrue(self.store.delete_voice_profile(created["id"]))
        # Default voice profile cannot be deleted
        self.assertFalse(self.store.delete_voice_profile("executive-thought-leader"))

    def test_session_messages_runs_and_draft_versioning(self) -> None:
        session = self.store.create_session(
            topic="Scaling AI Agents in Production",
            audience="CTOs",
            keywords="ai agents, evals",
        )
        sid = session["id"]
        self.assertEqual(session["status"], "idle")

        m1 = self.store.add_message(sid, "user", "Write about AI agents.", agent_stage="brief")
        m2 = self.store.add_message(sid, "assistant", "Drafting strategy...", agent_stage="strategist")
        self.assertEqual(m1["role"], "user")
        self.assertEqual(m2["agent_stage"], "strategist")

        run = self.store.record_agent_run(
            session_id=sid,
            stage="strategist",
            status="completed",
            input_summary="Topic brief",
            output={"working_title": "AI Agents That Ship"},
            provider="demo",
            model="demo-studio-v1",
            prompt_tokens=150,
            completion_tokens=220,
            duration_ms=110,
        )
        self.assertEqual(run["output"]["working_title"], "AI Agents That Ship")

        d1 = self.store.save_draft(
            session_id=sid,
            title="AI Agents v1",
            markdown_content="# AI Agents v1\n\nFirst draft body here.",
            quality={"overall_score": 82},
            change_summary="Initial draft",
        )
        d2 = self.store.save_draft(
            session_id=sid,
            title="AI Agents v2",
            markdown_content="# AI Agents v2\n\nPolished body with more detail and depth.",
            quality={"overall_score": 93},
            change_summary="Polished revision",
        )
        self.assertEqual(d1["version"], 1)
        self.assertEqual(d2["version"], 2)

        full = self.store.get_session(sid)
        assert full is not None
        self.assertEqual(len(full["messages"]), 2)
        self.assertEqual(len(full["agent_runs"]), 1)
        self.assertEqual(len(full["drafts"]), 2)
        self.assertEqual(full["latest_draft"]["version"], 2)
        self.assertEqual(full["quality_score"], 93)

        # Search filtering
        found = self.store.list_sessions(search="Agents")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["draft_count"], 2)
        self.assertEqual(found[0]["message_count"], 2)

        # Cascade delete
        self.assertTrue(self.store.delete_session(sid))
        self.assertIsNone(self.store.get_session(sid))


if __name__ == "__main__":
    unittest.main()
