"""Unit tests for strategic model routing, OpenTelemetry tracing, JSON logging, PII redaction & Secret Manager."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import unittest
from pathlib import Path

from blog_agent.llm import build_routed_models
from blog_agent.observability import (
    StructuredJsonFormatter,
    clear_recorded_spans,
    get_recorded_spans,
    init_telemetry,
    redact_pii,
    redact_structure,
    traced_span,
)
from blog_agent.secrets import SecretManagerResolver


class TestObservabilityRoutingAndSecrets(unittest.TestCase):
    def test_strategic_tiered_model_routing_and_escalation(self) -> None:
        bundle = build_routed_models(
            provider_name="gemini",
            fast_model="gemini-2.5-flash",
            reasoning_model="gemini-2.5-pro",
            api_key="dummy-test-key",
        )
        m_research, tier_research = bundle.model_for_stage("research_agent")
        m_strat, tier_strat = bundle.model_for_stage("strategist_agent")
        m_arch_std, tier_arch_std = bundle.model_for_stage(
            "architect_agent", target_words=1000, blog_type="Thought Leadership"
        )
        m_arch_deep, tier_arch_deep = bundle.model_for_stage(
            "architect_agent", target_words=2000, blog_type="Technical Deep-Dive"
        )
        m_writer, tier_writer = bundle.model_for_stage("writer_agent")
        m_critic, tier_critic = bundle.model_for_stage("critic_agent")
        m_editor, tier_editor = bundle.model_for_stage("editor_agent")

        self.assertEqual((m_research.model, tier_research), ("gemini-2.5-flash", "fast"))
        self.assertEqual((m_strat.model, tier_strat), ("gemini-2.5-flash", "fast"))
        self.assertEqual((m_arch_std.model, tier_arch_std), ("gemini-2.5-flash", "fast"))
        self.assertEqual((m_arch_deep.model, tier_arch_deep), ("gemini-2.5-pro", "reasoning"))
        self.assertEqual((m_writer.model, tier_writer), ("gemini-2.5-pro", "reasoning"))
        self.assertEqual((m_critic.model, tier_critic), ("gemini-2.5-pro", "reasoning"))
        self.assertEqual((m_editor.model, tier_editor), ("gemini-2.5-pro", "reasoning"))

    def test_pii_and_secret_redaction(self) -> None:
        raw = (
            "Contact jane.doe@corp.io or 415-555-2345, SSN 123-45-6789, "
            "key AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz123456, "
            "token ghp_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789."
        )
        scrubbed = redact_pii(raw)
        self.assertNotIn("jane.doe@corp.io", scrubbed)
        self.assertNotIn("415-555-2345", scrubbed)
        self.assertNotIn("123-45-6789", scrubbed)
        self.assertNotIn("AIzaSy", scrubbed)
        self.assertNotIn("ghp_", scrubbed)
        self.assertIn("[REDACTED_EMAIL]", scrubbed)
        self.assertIn("[REDACTED_PHONE]", scrubbed)
        self.assertIn("[REDACTED_SSN]", scrubbed)

        struct = redact_structure({"api_key": "super-secret", "user": "alice@example.com"})
        self.assertEqual(struct["api_key"], "[REDACTED_SECRET]")
        self.assertEqual(struct["user"], "[REDACTED_EMAIL]")

    def test_structured_json_logging_with_otel_trace_correlation(self) -> None:
        init_telemetry(service_name="test-blog-agent")
        clear_recorded_spans()
        formatter = StructuredJsonFormatter()

        with traced_span("test.root.span", {"user.email": "bob@example.com"}):
            rec = logging.LogRecord(
                name="blog_agent.test",
                level=logging.INFO,
                pathname=__file__,
                lineno=1,
                msg="Processing request for bob@example.com",
                args=(),
                exc_info=None,
            )
            rec.api_key = "secret-value-123"
            formatted = formatter.format(rec)
            parsed = json.loads(formatted)
            self.assertEqual(parsed["severity"], "INFO")
            self.assertNotIn("bob@example.com", parsed["message"])
            self.assertIn("[REDACTED_EMAIL]", parsed["message"])
            self.assertEqual(parsed["fields"]["api_key"], "[REDACTED_SECRET]")
            self.assertTrue(parsed.get("trace_id"))
            self.assertTrue(parsed.get("span_id"))

        spans = get_recorded_spans(limit=10)
        self.assertTrue(any(s["name"] == "test.root.span" for s in spans))
        target_span = next(s for s in spans if s["name"] == "test.root.span")
        self.assertEqual(target_span["attributes"]["user.email"], "[REDACTED_EMAIL]")

    def test_secret_manager_resolver_file_and_env_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            secret_file = Path(tmp) / "google_api_key.txt"
            secret_file.write_text("file-injected-secret\n", encoding="utf-8")

            old_file = os.environ.get("TEST_SM_KEY_FILE")
            old_env = os.environ.get("TEST_SM_KEY")
            try:
                os.environ["TEST_SM_KEY_FILE"] = str(secret_file)
                os.environ["TEST_SM_KEY"] = "env-fallback-secret"
                resolver = SecretManagerResolver(enable_secret_manager=False)
                res = resolver.resolve(env_var_names=("TEST_SM_KEY",), secret_name="demo-secret")
                self.assertEqual(res.source, "secret_file")
                self.assertEqual(res.value, "file-injected-secret")

                del os.environ["TEST_SM_KEY_FILE"]
                resolver2 = SecretManagerResolver(enable_secret_manager=False)
                res2 = resolver2.resolve(env_var_names=("TEST_SM_KEY",), secret_name="demo-secret")
                self.assertEqual(res2.source, "env")
                self.assertEqual(res2.value, "env-fallback-secret")
            finally:
                if old_file is None:
                    os.environ.pop("TEST_SM_KEY_FILE", None)
                else:
                    os.environ["TEST_SM_KEY_FILE"] = old_file
                if old_env is None:
                    os.environ.pop("TEST_SM_KEY", None)
                else:
                    os.environ["TEST_SM_KEY"] = old_env


if __name__ == "__main__":
    unittest.main()
