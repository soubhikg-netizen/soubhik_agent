"""Unit tests for custom ADK tools (docstrings, guided error handling) and strict Pydantic schemas."""

from __future__ import annotations

import inspect
import unittest

from pydantic import ValidationError

from blog_agent.agent import (
    ALL_CUSTOM_TOOLS,
    create_architect_agent,
    create_chat_editor_agent,
    create_critic_agent,
    create_editor_agent,
    create_strategist_agent,
    create_writer_agent,
)
from blog_agent.llm import DemoStudioAdkLlm
from blog_agent.schemas import (
    BlogBriefInput,
    BlogOutlineOutput,
    ChatRefinementOutput,
    EditorialStrategyOutput,
    PolishedBlogBundleOutput,
    QualityCritiqueOutput,
)
from blog_agent.tools import (
    analyze_blog_draft_metrics,
    check_seo_metadata_compliance,
    get_voice_profile_guidelines,
    save_editorial_artifact,
    search_past_blog_sessions,
)


class TestCustomToolsAndPydanticSchemas(unittest.TestCase):
    def test_all_custom_tools_have_rich_docstrings_and_type_annotations(self) -> None:
        self.assertGreaterEqual(len(ALL_CUSTOM_TOOLS), 5)
        for fn in ALL_CUSTOM_TOOLS:
            doc = inspect.getdoc(fn) or ""
            self.assertIn("Args:", doc, f"{fn.__name__} missing Args section in docstring")
            self.assertIn("Returns:", doc, f"{fn.__name__} missing Returns section in docstring")
            sig = inspect.signature(fn)
            self.assertNotEqual(sig.return_annotation, inspect.Signature.empty)

    def test_adk_agents_bind_strict_pydantic_output_schemas(self) -> None:
        model = DemoStudioAdkLlm()
        self.assertIs(create_strategist_agent(model).output_schema, EditorialStrategyOutput)
        self.assertIs(create_architect_agent(model).output_schema, BlogOutlineOutput)
        self.assertIs(create_critic_agent(model).output_schema, QualityCritiqueOutput)
        self.assertIs(create_editor_agent(model).output_schema, PolishedBlogBundleOutput)
        self.assertIs(create_chat_editor_agent(model).output_schema, ChatRefinementOutput)
        writer = create_writer_agent(model)
        self.assertGreaterEqual(len(writer.tools), 3)

    def test_get_voice_profile_guidelines_success_and_guided_error(self) -> None:
        ok = get_voice_profile_guidelines("technical-architect")
        self.assertEqual(ok["status"], "ok")
        self.assertEqual(ok["profile"]["id"], "technical-architect")

        empty_err = get_voice_profile_guidelines("")
        self.assertEqual(empty_err["status"], "error")
        self.assertEqual(empty_err["error_code"], "EMPTY_PROFILE_ID")
        self.assertIn("recovery_hint", empty_err)
        self.assertTrue(empty_err["available_profiles"])

        not_found = get_voice_profile_guidelines("nonexistent-voice")
        self.assertEqual(not_found["status"], "error")
        self.assertEqual(not_found["error_code"], "VOICE_PROFILE_NOT_FOUND")
        self.assertIn("recovery_hint", not_found)

    def test_analyze_blog_draft_metrics_success_cliches_and_guided_error(self) -> None:
        short_err = analyze_blog_draft_metrics("Too short", "finops")
        self.assertEqual(short_err["status"], "error")
        self.assertEqual(short_err["error_code"], "DRAFT_TOO_SHORT")
        self.assertIn("recovery_hint", short_err)

        range_err = analyze_blog_draft_metrics("# Valid Title\n\n" + "word " * 50, "finops", target_words=50)
        self.assertEqual(range_err["status"], "error")
        self.assertEqual(range_err["error_code"], "INVALID_TARGET_WORDS")

        sample = (
            "# Cloud FinOps Playbook\n\n"
            "In today's fast-paced world, cloud finops matters.\n\n"
            "## Section One\n\n- Point A\n- Point B\n\n"
            "## Section Two\n\n| A | B |\n|---|---|\n| 1 | 2 |\n"
        )
        ok = analyze_blog_draft_metrics(sample, "cloud finops", target_words=800)
        self.assertEqual(ok["status"], "ok")
        self.assertIn("in today's fast-paced world", ok["metrics"]["cliches_detected"])
        self.assertTrue(ok["metrics"]["has_table"])
        self.assertTrue(ok["metrics"]["primary_keyword_in_h1"])

    def test_check_seo_metadata_compliance_and_guided_errors(self) -> None:
        missing = check_seo_metadata_compliance("", "desc", "slug", "kw")
        self.assertEqual(missing["status"], "error")
        self.assertEqual(missing["error_code"], "MISSING_SEO_FIELDS")
        self.assertIn("recovery_hint", missing)

        good = check_seo_metadata_compliance(
            meta_title="Cloud FinOps Playbook for Engineering Leaders",
            meta_description=(
                "Learn practical cloud FinOps unit economics, cost guardrails, and a 30-day "
                "rollout playbook to reduce cloud spend without slowing engineering velocity."
            ),
            slug="cloud-finops-playbook",
            primary_keyword="cloud finops",
        )
        self.assertEqual(good["status"], "ok")
        self.assertTrue(good["is_compliant"])

        bad = check_seo_metadata_compliance(
            meta_title="A" * 80,
            meta_description="Too short",
            slug="Invalid Slug!",
            primary_keyword="missing-kw",
        )
        self.assertEqual(bad["status"], "ok")
        self.assertFalse(bad["is_compliant"])
        self.assertGreaterEqual(len(bad["issues"]), 3)

    def test_search_past_sessions_and_save_artifact_guided_errors(self) -> None:
        q_err = search_past_blog_sessions("")
        self.assertEqual(q_err["status"], "error")
        self.assertIn("recovery_hint", q_err)

        lim_err = search_past_blog_sessions("cloud", limit=99)
        self.assertEqual(lim_err["status"], "error")
        self.assertEqual(lim_err["error_code"], "INVALID_LIMIT")

        art_err = save_editorial_artifact("Good Title", "Missing H1 heading body.", "summary")
        self.assertEqual(art_err["status"], "error")
        self.assertEqual(art_err["error_code"], "MISSING_H1_HEADING")
        self.assertIn("recovery_hint", art_err)

        art_ok = save_editorial_artifact(
            "Valid Post Title",
            "# Valid Post Title\n\nReach me at john.doe@example.com for details. " + ("Great insight here. " * 15),
            "Initial save",
        )
        self.assertEqual(art_ok["status"], "ok")
        self.assertTrue(art_ok["pii_redacted"])

    def test_pydantic_brief_validation_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(ValidationError):
            BlogBriefInput(topic="ab", target_words=50)


if __name__ == "__main__":
    unittest.main()
