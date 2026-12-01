"""Custom Google ADK tool functions with strict typing, clear docstrings, and guided error handling.

Every custom tool follows a uniform structured contract:
- On success: ``{"status": "ok", ...}``
- On recoverable input/state errors:
  ``{"status": "error", "error_code": "...", "message": "...", "recovery_hint": "..."}``
so the calling LLM agent can self-correct deterministically instead of hallucinating or crashing.
"""

from __future__ import annotations

import re
from typing import Any

from google.adk.tools import ToolContext

from blog_agent.observability import get_logger, redact_pii, traced_span
from blog_agent.storage import BlogStorage, DEFAULT_VOICE_PROFILES

logger = get_logger(__name__)

BANNED_CLICHE_PATTERNS: tuple[str, ...] = (
    "in today's fast-paced world",
    "in the ever-evolving landscape",
    "have you ever wondered",
    "imagine a world where",
    "delve into",
    "tapestry of",
    "game-changer",
    "in conclusion, it is clear that",
    "at the end of the day",
)

SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _tool_error(
    error_code: str,
    message: str,
    recovery_hint: str,
    **extra: Any,
) -> dict[str, Any]:
    """Build a consistent, LLM-actionable error response payload."""
    payload: dict[str, Any] = {
        "status": "error",
        "error_code": error_code,
        "message": message,
        "recovery_hint": recovery_hint,
    }
    payload.update(extra)
    return payload


def _active_storage(tool_context: ToolContext | None = None) -> BlogStorage | None:
    """Resolve the active BlogStorage instance registered for the current runtime (if available)."""
    if tool_context is not None:
        db_path = tool_context.state.get("temp:db_path")
        if db_path:
            try:
                return BlogStorage(db_path)
            except Exception:
                return None
    return None


def get_voice_profile_guidelines(
    profile_name_or_id: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Retrieve editorial voice and tone guidelines for a named author voice profile.

    Use this tool before writing or revising a blog post to load the author's exact
    stylistic standards, sentence rhythm preferences, and structural guardrails.

    Args:
        profile_name_or_id: The voice profile ID (for example,
            ``"executive-thought-leader"`` or ``"technical-architect"``) or a
            case-insensitive profile display name.
        tool_context: Injected Google ADK tool context for reading session state.

    Returns:
        A dictionary with ``status="ok"`` and the matched ``profile`` object
        (``id``, ``name``, ``description``, ``guidelines``), or ``status="error"``
        with ``available_profiles`` and a ``recovery_hint`` listing valid options.
    """
    with traced_span("adk.tool.get_voice_profile_guidelines", {"tool.input": profile_name_or_id}):
        query = (profile_name_or_id or "").strip()
        profiles = list(DEFAULT_VOICE_PROFILES)
        store = _active_storage(tool_context)
        if store is not None:
            try:
                profiles = store.list_voice_profiles()
            finally:
                store.close()

        available_ids = [p["id"] for p in profiles]
        if not query:
            return _tool_error(
                error_code="EMPTY_PROFILE_ID",
                message="Voice profile identifier cannot be empty.",
                recovery_hint=(
                    f"Retry get_voice_profile_guidelines with one of the available IDs: "
                    f"{', '.join(available_ids)}."
                ),
                available_profiles=available_ids,
            )

        lowered = query.lower()
        for profile in profiles:
            if profile["id"].lower() == lowered or profile["name"].lower() == lowered:
                if tool_context is not None:
                    tool_context.state["active_voice_profile_name"] = profile["name"]
                logger.info(
                    "Resolved editorial voice profile",
                    extra={"tool": "get_voice_profile_guidelines", "profile_id": profile["id"]},
                )
                return {
                    "status": "ok",
                    "profile": {
                        "id": profile["id"],
                        "name": profile["name"],
                        "description": profile["description"],
                        "guidelines": profile["guidelines"],
                    },
                }

        return _tool_error(
            error_code="VOICE_PROFILE_NOT_FOUND",
            message=f"No voice profile matched '{redact_pii(query)}'.",
            recovery_hint=(
                f"Call get_voice_profile_guidelines again using one of these valid profile IDs: "
                f"{', '.join(available_ids)}."
            ),
            available_profiles=available_ids,
        )


def analyze_blog_draft_metrics(
    markdown_content: str,
    primary_keyword: str,
    target_words: int = 1200,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Compute deterministic editorial quality, readability, cliché, and SEO metrics for a Markdown draft.

    Call this tool after drafting or revising a blog post to verify exact word count,
    heading structure, keyword placement, cliché detection, and length alignment before
    passing the draft to critique or publication.

    Args:
        markdown_content: Full Markdown text of the blog post draft (must be non-empty).
        primary_keyword: Primary SEO target keyword or phrase to verify in headings and body.
        target_words: Desired word count target between 200 and 6000 words (default: 1200).
        tool_context: Injected Google ADK tool context for recording metrics into session state.

    Returns:
        A dictionary with ``status="ok"`` and deterministic ``metrics`` (word_count,
        estimated_read_minutes, heading counts, keyword coverage, avg_sentence_words,
        cliches_detected, length_delta_pct, and actionable warnings), or ``status="error"``
        with a ``recovery_hint`` if arguments are invalid.
    """
    with traced_span(
        "adk.tool.analyze_blog_draft_metrics",
        {"tool.target_words": target_words, "tool.keyword": primary_keyword},
    ):
        text = (markdown_content or "").strip()
        if len(text) < 40:
            return _tool_error(
                error_code="DRAFT_TOO_SHORT",
                message="markdown_content is empty or too short to analyze (< 40 characters).",
                recovery_hint=(
                    "Pass the complete Markdown blog post (starting with `# <Title>`) "
                    "into analyze_blog_draft_metrics."
                ),
            )
        if target_words < 200 or target_words > 6000:
            return _tool_error(
                error_code="INVALID_TARGET_WORDS",
                message=f"target_words={target_words} is outside the supported range [200, 6000].",
                recovery_hint="Retry analyze_blog_draft_metrics with target_words between 200 and 6000.",
            )

        words = re.findall(r"\b[\w'-]+\b", text)
        word_count = len(words)
        lines = text.splitlines()
        h1_lines = [ln[2:].strip() for ln in lines if ln.startswith("# ")]
        h2_lines = [ln[3:].strip() for ln in lines if ln.startswith("## ")]
        h3_lines = [ln[4:].strip() for ln in lines if ln.startswith("### ")]
        has_table = any(ln.strip().startswith("|") and ln.strip().endswith("|") for ln in lines)
        has_blockquote = any(ln.strip().startswith("> ") for ln in lines)
        has_list = any(re.match(r"^\s*(?:[-*]|\d+\.)\s+", ln) for ln in lines)

        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip().split()) >= 3]
        avg_sentence_words = (
            round(sum(len(s.split()) for s in sentences) / len(sentences), 1) if sentences else 0.0
        )

        lower_text = text.lower()
        cliches = [phrase for phrase in BANNED_CLICHE_PATTERNS if phrase in lower_text]

        kw = (primary_keyword or "").strip().lower()
        kw_count = lower_text.count(kw) if kw else 0
        kw_in_h1 = bool(kw and any(kw in h.lower() for h in h1_lines))
        kw_in_h2 = bool(kw and any(kw in h.lower() for h in h2_lines))
        kw_density_pct = round((kw_count / max(1, word_count)) * 100.0, 2) if kw else 0.0

        delta_pct = round(((word_count - target_words) / target_words) * 100.0, 1)
        warnings: list[str] = []
        if not h1_lines:
            warnings.append("Missing H1 (`# Title`) heading at top of post.")
        if len(h2_lines) < 2:
            warnings.append("Add at least 2-4 H2 (`##`) sections to improve scannability.")
        if cliches:
            warnings.append(f"Remove banned cliché phrases: {', '.join(cliches)}.")
        if kw and kw_count == 0:
            warnings.append(f"Primary keyword '{primary_keyword}' does not appear in the draft.")
        if avg_sentence_words > 26:
            warnings.append("Average sentence length exceeds 26 words; tighten for readability.")

        metrics = {
            "word_count": word_count,
            "target_words": target_words,
            "length_delta_pct": delta_pct,
            "estimated_read_minutes": max(1, round(word_count / 220)),
            "h1_count": len(h1_lines),
            "h2_count": len(h2_lines),
            "h3_count": len(h3_lines),
            "has_table": has_table,
            "has_blockquote": has_blockquote,
            "has_list": has_list,
            "avg_sentence_words": avg_sentence_words,
            "primary_keyword_occurrences": kw_count,
            "primary_keyword_density_pct": kw_density_pct,
            "primary_keyword_in_h1": kw_in_h1,
            "primary_keyword_in_h2": kw_in_h2,
            "cliches_detected": cliches,
            "warnings": warnings,
        }
        if tool_context is not None:
            tool_context.state["draft_metrics"] = metrics

        logger.info(
            "Analyzed blog draft metrics",
            extra={
                "tool": "analyze_blog_draft_metrics",
                "word_count": word_count,
                "warnings_count": len(warnings),
            },
        )
        return {"status": "ok", "metrics": metrics}


def check_seo_metadata_compliance(
    meta_title: str,
    meta_description: str,
    slug: str,
    primary_keyword: str,
) -> dict[str, Any]:
    """Validate SEO metadata fields against search snippet and URL slug best practices.

    Use this tool to verify that meta titles fit within SERP display limits (30-60 chars),
    meta descriptions fall within optimal length (120-160 chars), the slug is valid
    lowercase kebab-case, and the primary keyword appears appropriately.

    Args:
        meta_title: Proposed HTML ``<title>`` / SEO headline.
        meta_description: Proposed HTML meta description snippet.
        slug: Proposed URL path segment (lowercase letters, digits, hyphens only).
        primary_keyword: Primary SEO target keyword phrase.

    Returns:
        A dictionary with ``status="ok"``, ``is_compliant`` boolean, character length
        counts, and concrete ``issues`` list for any rule violation; or ``status="error"``
        with a ``recovery_hint`` if required inputs are missing.
    """
    with traced_span("adk.tool.check_seo_metadata_compliance", {"tool.slug": slug}):
        title = (meta_title or "").strip()
        desc = (meta_description or "").strip()
        clean_slug = (slug or "").strip()
        kw = (primary_keyword or "").strip().lower()

        if not title or not desc or not clean_slug:
            missing = [
                name
                for name, val in (
                    ("meta_title", title),
                    ("meta_description", desc),
                    ("slug", clean_slug),
                )
                if not val
            ]
            return _tool_error(
                error_code="MISSING_SEO_FIELDS",
                message=f"Required SEO fields are empty: {', '.join(missing)}.",
                recovery_hint=(
                    "Provide non-empty meta_title (<=60 chars), meta_description (120-160 chars), "
                    "and a lowercase hyphenated slug, then call check_seo_metadata_compliance again."
                ),
                missing_fields=missing,
            )

        issues: list[str] = []
        if len(title) > 60:
            issues.append(f"meta_title is {len(title)} chars (truncate to <= 60 chars to prevent SERP ellipsis).")
        elif len(title) < 25:
            issues.append(f"meta_title is short ({len(title)} chars); aim for 35-60 chars.")

        if len(desc) > 160:
            issues.append(f"meta_description is {len(desc)} chars (shorten to 120-160 chars).")
        elif len(desc) < 100:
            issues.append(f"meta_description is {len(desc)} chars (expand to 120-160 chars).")

        if not SLUG_PATTERN.match(clean_slug):
            issues.append("slug must contain only lowercase letters, numbers, and single hyphens.")

        if kw and kw not in title.lower() and kw not in desc.lower():
            issues.append(f"Include primary keyword '{primary_keyword}' in meta_title or meta_description.")

        return {
            "status": "ok",
            "is_compliant": len(issues) == 0,
            "meta_title_length": len(title),
            "meta_description_length": len(desc),
            "slug_valid": bool(SLUG_PATTERN.match(clean_slug)),
            "issues": issues,
        }


def search_past_blog_sessions(
    query: str,
    limit: int = 5,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search previously stored blog sessions in SQLite to avoid overlap and suggest cross-links.

    Call this tool before drafting to inspect prior blog posts on related topics so you
    can differentiate your angle or reference earlier articles consistently.

    Args:
        query: Search phrase matching past blog titles, topics, or keywords.
        limit: Maximum number of matching sessions to return (1 to 20, default: 5).
        tool_context: Injected Google ADK tool context containing the active database path.

    Returns:
        A dictionary with ``status="ok"``, ``match_count``, and matching ``sessions``
        summaries, or ``status="error"`` with a ``recovery_hint`` if arguments are invalid.
    """
    with traced_span("adk.tool.search_past_blog_sessions", {"tool.limit": limit}):
        clean_query = (query or "").strip()
        if not clean_query:
            return _tool_error(
                error_code="EMPTY_SEARCH_QUERY",
                message="Search query cannot be empty.",
                recovery_hint="Pass a concise topic keyword (e.g., 'cloud finops' or 'AI agents') to search_past_blog_sessions.",
            )
        if limit < 1 or limit > 20:
            return _tool_error(
                error_code="INVALID_LIMIT",
                message=f"limit={limit} must be between 1 and 20.",
                recovery_hint="Retry search_past_blog_sessions with limit set between 1 and 20.",
            )

        store = _active_storage(tool_context)
        if store is None:
            return {
                "status": "ok",
                "match_count": 0,
                "sessions": [],
                "note": "No persistent local blog library attached to this standalone session.",
            }

        try:
            current_sid = tool_context.state.get("temp:session_id") if tool_context else None
            rows = store.list_sessions(search=clean_query)
            matches = [
                {
                    "session_id": r["id"],
                    "title": r["title"],
                    "topic": r["topic"],
                    "status": r["status"],
                    "quality_score": r.get("quality_score"),
                }
                for r in rows
                if r["id"] != current_sid
            ][:limit]
            return {"status": "ok", "match_count": len(matches), "sessions": matches}
        except Exception as exc:
            return _tool_error(
                error_code="STORAGE_QUERY_FAILED",
                message=f"Failed to query past blog sessions: {redact_pii(str(exc))}",
                recovery_hint="Proceed with drafting without internal cross-links; storage will be checked by the operator.",
            )
        finally:
            store.close()


def save_editorial_artifact(
    title: str,
    markdown_content: str,
    change_summary: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Validate, PII-scrub, and stage a Markdown editorial artifact in ADK session state.

    Use this tool when finalizing a draft revision so structural checks and PII scrubbing
    run before handoff to the Critic or Managing Editor.

    Args:
        title: Headline for the blog post artifact (minimum 5 characters).
        markdown_content: Complete Markdown body starting with an H1 heading (`# Title`).
        change_summary: Short 1-sentence description of what changed in this revision.
        tool_context: Injected Google ADK tool context for persisting the artifact snapshot.

    Returns:
        A dictionary with ``status="ok"``, ``word_count``, and ``pii_redacted`` flag,
        or ``status="error"`` with a ``recovery_hint`` if validation fails.
    """
    with traced_span("adk.tool.save_editorial_artifact"):
        clean_title = (title or "").strip()
        clean_md = (markdown_content or "").strip()
        clean_summary = (change_summary or "").strip()

        if len(clean_title) < 5:
            return _tool_error(
                error_code="INVALID_TITLE",
                message="Artifact title must be at least 5 characters.",
                recovery_hint="Provide a descriptive headline in `title` and call save_editorial_artifact again.",
            )
        if not clean_md.startswith("# "):
            return _tool_error(
                error_code="MISSING_H1_HEADING",
                message="markdown_content must begin with a level-1 Markdown heading (`# <Title>`).",
                recovery_hint=f"Prepend `# {clean_title}\\n\\n` to markdown_content and retry save_editorial_artifact.",
            )
        if len(clean_md.split()) < 30:
            return _tool_error(
                error_code="INSUFFICIENT_CONTENT",
                message="markdown_content is too brief (< 30 words) to save as a blog artifact.",
                recovery_hint="Pass the full blog post Markdown rather than an excerpt or summary.",
            )

        scrubbed_md = redact_pii(clean_md)
        pii_redacted = scrubbed_md != clean_md
        artifact = {
            "title": redact_pii(clean_title),
            "markdown_content": scrubbed_md,
            "change_summary": redact_pii(clean_summary) or "Staged editorial artifact",
            "word_count": len(scrubbed_md.split()),
            "pii_redacted": pii_redacted,
        }
        if tool_context is not None:
            tool_context.state["staged_editorial_artifact"] = artifact
        return {
            "status": "ok",
            "word_count": artifact["word_count"],
            "pii_redacted": pii_redacted,
            "message": "Editorial artifact validated and staged successfully.",
        }
