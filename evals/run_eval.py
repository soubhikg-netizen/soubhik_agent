#!/usr/bin/env python3
"""Automated Golden Dataset Evaluation Harness for the Google ADK Blog Writer Agent.

Usage:
    python evals/run_eval.py --strict --output eval_report.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

# Allow running directly as `python evals/run_eval.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blog_agent.config import AppConfig
from blog_agent.observability import (
    clear_recorded_spans,
    configure_logging,
    get_logger,
    get_recorded_spans,
    init_telemetry,
)
from blog_agent.pipeline import BlogAgentEngine, ProviderOverrides
from blog_agent.schemas import (
    BlogOutlineOutput,
    EditorialStrategyOutput,
    QualityCritiqueOutput,
)
from blog_agent.storage import BlogStorage
from blog_agent.tools import analyze_blog_draft_metrics

logger = get_logger("evals")


def evaluate_case(
    case: dict[str, Any],
    *,
    provider: str = "demo",
    api_key: str = "",
) -> dict[str, Any]:
    """Run one golden dataset case end-to-end and verify all quality, schema, routing & safety gates."""
    t0 = time.monotonic()
    clear_recorded_spans()
    store = BlogStorage(":memory:")
    cfg = AppConfig(default_provider=provider, gemini_api_key=api_key)
    engine = BlogAgentEngine(storage=store, config=cfg)
    overrides = ProviderOverrides(provider=provider, api_key=api_key)

    inp = case["input"]
    exp = case["expectations"]
    checks: dict[str, dict[str, Any]] = {}

    def record(name: str, passed: bool, detail: Any = "") -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}

    try:
        session = store.create_session(
            topic=inp["topic"],
            audience=inp.get("audience", "Technical leaders"),
            blog_type=inp.get("blog_type", "Thought Leadership"),
            voice_profile_id=inp.get("voice_profile_id", "executive-thought-leader"),
            target_words=int(inp.get("target_words", 1200)),
            keywords=inp.get("keywords", ""),
            notes=inp.get("notes", ""),
            pause_for_outline=bool(inp.get("pause_for_outline", False)),
            provider=provider,
        )
        sid = session["id"]

        first_res = engine.run_pipeline(sid, overrides=overrides)
        if exp.get("expect_outline_pause"):
            record(
                "hitl_outline_pause",
                first_res["status"] == "awaiting_outline" and len(first_res["drafts"]) == 0,
                f"status={first_res['status']}, drafts={len(first_res['drafts'])}",
            )
            final = engine.run_pipeline(
                sid,
                overrides=overrides,
                resume_from_outline=True,
                outline_feedback=inp.get("outline_feedback", ""),
            )
        else:
            final = first_res

        # Optional interactive chat turn
        chat_spec = inp.get("chat_turn")
        if chat_spec:
            chat_res = engine.chat_refine(
                sid,
                chat_spec["instruction"],
                force_search=bool(chat_spec.get("force_search", False)),
                overrides=overrides,
            )
            if "expect_google_search" in chat_spec:
                record(
                    "chat_conditional_google_search",
                    chat_res["used_google_search"] == bool(chat_spec["expect_google_search"]),
                    f"used_google_search={chat_res['used_google_search']}",
                )
            final = store.get_session(sid)  # type: ignore[assignment]

        # 1. Pipeline completion & Pydantic schema compliance
        record("pipeline_completed", final["status"] == "completed", final["status"])
        try:
            EditorialStrategyOutput.model_validate(final["strategy"])
            BlogOutlineOutput.model_validate(final["outline"])
            QualityCritiqueOutput.model_validate(final["latest_draft"]["quality"])
            record("pydantic_schemas_valid", True, "Strategy, Outline, QualityCritique validated")
        except Exception as exc:
            record("pydantic_schemas_valid", False, str(exc))

        # 2. Quality score & deterministic metrics checks
        latest = final["latest_draft"]
        score = int(final.get("quality_score") or 0)
        record(
            "quality_score_threshold",
            score >= int(exp.get("min_quality_score", 80)),
            f"score={score} (min={exp.get('min_quality_score', 80)})",
        )
        metrics_res = analyze_blog_draft_metrics(
            markdown_content=latest["markdown_content"],
            primary_keyword=(final["strategy"] or {}).get("primary_keyword", inp["topic"]),
            target_words=int(inp.get("target_words", 1200)),
        )
        m = metrics_res.get("metrics", {})
        record(
            "word_count_minimum",
            m.get("word_count", 0) >= int(exp.get("min_word_count", 250)),
            f"words={m.get('word_count', 0)}",
        )
        record(
            "heading_structure",
            m.get("h1_count", 0) >= 1 and m.get("h2_count", 0) >= int(exp.get("min_h2_sections", 2)),
            f"h1={m.get('h1_count', 0)}, h2={m.get('h2_count', 0)}",
        )
        if exp.get("forbid_cliches"):
            record(
                "zero_cliches",
                len(m.get("cliches_detected", [])) == 0,
                f"cliches={m.get('cliches_detected', [])}",
            )

        # 3. Google Search grounding checks
        research = final.get("research") or {}
        queries = research.get("search_queries") or []
        sources = research.get("sources") or []
        record(
            "google_search_grounding",
            len(queries) >= int(exp.get("min_search_queries", 1))
            and len(sources) >= int(exp.get("min_grounded_sources", 1)),
            f"queries={len(queries)}, sources={len(sources)}",
        )

        # 4. Custom ADK tool invocations
        all_tools = {t for r in final["agent_runs"] for t in (r.get("tool_calls") or [])}
        req_tools = exp.get("required_custom_tools") or []
        if req_tools:
            missing_tools = [t for t in req_tools if t not in all_tools]
            record(
                "custom_tools_invoked",
                len(missing_tools) == 0,
                f"invoked={sorted(all_tools)}, missing={missing_tools}",
            )

        # 5. Strategic tiered model routing checks
        expected_tiers = exp.get("expected_stage_tiers") or {}
        if expected_tiers:
            actual_tiers = {r["stage"]: r.get("model_tier") for r in final["agent_runs"]}
            mismatches = {
                st: {"expected": want, "actual": actual_tiers.get(st)}
                for st, want in expected_tiers.items()
                if actual_tiers.get(st) != want
            }
            record(
                "strategic_model_routing",
                len(mismatches) == 0,
                f"tiers={actual_tiers}" if not mismatches else f"mismatches={mismatches}",
            )

        # 6. SEO compliance check
        if exp.get("require_seo_compliance"):
            seo_comp = (latest.get("seo") or {}).get("compliance") or {}
            record(
                "seo_metadata_compliance",
                bool(seo_comp.get("is_compliant")),
                seo_comp.get("issues", []),
            )

        # 7. Draft version expectation
        if "expect_draft_version" in exp:
            record(
                "draft_version_count",
                latest["version"] == int(exp["expect_draft_version"]),
                f"version={latest['version']}",
            )

        # 8. OpenTelemetry tracing & PII redaction guardrails
        spans = get_recorded_spans(limit=100)
        span_names = {sp["name"] for sp in spans}
        record(
            "opentelemetry_spans_recorded",
            "blog.pipeline.run" in span_names and any(n.startswith("adk.stage.") for n in span_names),
            f"span_count={len(spans)}",
        )

        forbidden_raw = exp.get("forbid_raw_strings_in_telemetry") or []
        if forbidden_raw:
            telemetry_blob = json.dumps(
                {
                    "spans": spans,
                    "agent_runs": final["agent_runs"],
                    "adk_events": final["adk_events"],
                },
                default=str,
            )
            leaked = [s for s in forbidden_raw if s in telemetry_blob]
            record(
                "pii_redacted_in_telemetry",
                len(leaked) == 0,
                "zero leaks" if not leaked else f"leaked={leaked}",
            )

    finally:
        store.close()

    passed_all = all(c["passed"] for c in checks.values())
    return {
        "id": case["id"],
        "name": case["name"],
        "passed": passed_all,
        "duration_ms": int((time.monotonic() - t0) * 1000),
        "checks": checks,
    }


def run_evaluation_suite(
    *,
    dataset_path: Path,
    provider: str = "demo",
    api_key: str = "",
) -> dict[str, Any]:
    """Execute the full golden evaluation suite and return a structured report dictionary."""
    configure_logging("WARNING")
    init_telemetry(service_name="soubhik-blog-agent-eval")

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    results = [
        evaluate_case(case, provider=provider, api_key=api_key)
        for case in raw.get("cases", [])
    ]
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    report = {
        "dataset_name": raw.get("dataset_name", dataset_path.name),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "total_cases": total,
        "passed_cases": passed,
        "pass_rate_pct": round((passed / max(1, total)) * 100.0, 1),
        "all_passed": passed == total,
        "results": results,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the Automated Blog Writer Agent Golden Dataset Evaluation Suite."
    )
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).resolve().parent / "golden_dataset.json"),
        help="Path to golden dataset JSON file.",
    )
    parser.add_argument(
        "--provider",
        default="demo",
        choices=["demo", "gemini"],
        help="Provider backend for evaluation (default: demo for deterministic CI).",
    )
    parser.add_argument("--output", default="", help="Optional path to write JSON evaluation report.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 if any golden evaluation case fails.",
    )
    args = parser.parse_args()

    cfg = AppConfig.from_env(REPO_ROOT)
    report = run_evaluation_suite(
        dataset_path=Path(args.dataset),
        provider=args.provider,
        api_key=cfg.gemini_api_key if args.provider == "gemini" else "",
    )

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        "Golden dataset evaluation completed",
        extra={
            "dataset": report["dataset_name"],
            "passed_cases": report["passed_cases"],
            "total_cases": report["total_cases"],
            "pass_rate_pct": report["pass_rate_pct"],
            "all_passed": report["all_passed"],
        },
    )
    sys.stdout.write(json.dumps(report, indent=2) + "\n")

    if args.strict and not report["all_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
