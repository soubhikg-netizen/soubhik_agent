"""Google ADK Runner orchestration with strategic model routing, OpenTelemetry tracing, and PII scrubbing."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import html
import json
import queue
import re
import threading
import time
from typing import Any

from google.adk import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from blog_agent.agent import (
    build_chat_refinement_workflow,
    build_full_blog_workflow,
    build_planning_workflow,
    build_production_workflow,
    create_critic_agent,
)
from blog_agent.config import AppConfig
from blog_agent.llm import (
    LLMError,
    RoutedModelBundle,
    build_routed_models,
    extract_grounding_metadata,
    parse_json_response,
)
from blog_agent.observability import (
    current_trace_id,
    get_logger,
    redact_pii,
    redact_structure,
    traced_span,
)
from blog_agent.schemas import (
    BlogOutlineOutput,
    ChatRefinementOutput,
    EditorialStrategyOutput,
    PolishedBlogBundleOutput,
    QualityCritiqueOutput,
)
from blog_agent.storage import BlogStorage
from blog_agent.tools import check_seo_metadata_compliance

logger = get_logger(__name__)

APP_NAME = "soubhik_blog_agent"
DEFAULT_USER_ID = "blog_author"

AGENT_TO_STAGE: dict[str, tuple[str, str]] = {
    "research_agent": ("research", "Web Researcher (Google Search)"),
    "strategist_agent": ("strategist", "Editorial Strategist"),
    "architect_agent": ("architect", "Outline Architect"),
    "writer_agent": ("writer", "Long-Form Writer"),
    "critic_agent": ("critic", "Quality Critic"),
    "editor_agent": ("editor", "Managing Editor & SEO"),
    "chat_search_agent": ("chat_search", "Co-Editor Web Search"),
    "chat_editor_agent": ("chat_refiner", "Interactive Co-Editor"),
}


@dataclass
class ProviderOverrides:
    provider: str = ""
    model: str = ""
    reasoning_model: str = ""
    api_key: str = ""
    base_url: str = ""


class EventBus:
    """Thread-safe in-memory pub/sub for Server-Sent Events (SSE)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[str, list[queue.Queue[dict[str, Any]]]] = {}

    def subscribe(self, channel: str) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=250)
        with self._lock:
            self._subscribers.setdefault(channel, []).append(q)
        return q

    def unsubscribe(self, channel: str, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            subs = self._subscribers.get(channel)
            if subs and q in subs:
                subs.remove(q)
            if subs is not None and not subs:
                self._subscribers.pop(channel, None)

    def publish(self, channel: str, event_type: str, data: dict[str, Any]) -> None:
        event = {"type": event_type, "data": data}
        with self._lock:
            targets = list(self._subscribers.get(channel, []))
            if channel != "global":
                targets.extend(self._subscribers.get("global", []))
        for q in targets:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass


def _event_node_name(event: Any) -> str:
    """Resolve the active ADK node/agent name from Event.node_info or Event.author."""
    node_info = getattr(event, "node_info", None)
    if node_info and getattr(node_info, "path", None):
        leaf = node_info.path.split("/")[-1].split("@")[0]
        if leaf:
            return leaf
    return str(getattr(event, "author", "") or "")


def _event_text(event: Any) -> str:
    content = getattr(event, "content", None)
    if not content or not getattr(content, "parts", None):
        return ""
    return "".join(p.text for p in content.parts if getattr(p, "text", None)).strip()


def _event_usage(event: Any) -> tuple[int, int]:
    usage = getattr(event, "usage_metadata", None)
    if not usage:
        return 0, 0
    return (
        int(getattr(usage, "prompt_token_count", 0) or 0),
        int(getattr(usage, "candidates_token_count", 0) or 0),
    )


def _merge_research(
    existing: dict[str, Any] | None,
    *,
    summary: str = "",
    grounding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "summary": (existing or {}).get("summary", ""),
        "search_queries": list((existing or {}).get("search_queries", [])),
        "sources": list((existing or {}).get("sources", [])),
    }
    if summary.strip():
        merged["summary"] = (
            f"{merged['summary']}\n\n---\n\n{summary.strip()}"
            if merged["summary"].strip() and summary.strip() not in merged["summary"]
            else summary.strip()
        )
    if grounding:
        seen_q = set(merged["search_queries"])
        for q in grounding.get("search_queries", []):
            if q and q not in seen_q:
                seen_q.add(q)
                merged["search_queries"].append(q)
        seen_u = {s.get("url") for s in merged["sources"]}
        for src in grounding.get("sources", []):
            url = src.get("url")
            if url and url not in seen_u:
                seen_u.add(url)
                merged["sources"].append(src)
    return merged


class BlogAgentEngine:
    """Executes Google ADK Workflows via `google.adk.Runner` with tiered routing & OpenTelemetry."""

    def __init__(self, storage: BlogStorage, config: AppConfig) -> None:
        self.storage = storage
        self.config = config
        self.events = EventBus()
        self._active_sessions: set[str] = set()
        self._active_lock = threading.Lock()

    def resolve_routed_models(
        self, overrides: ProviderOverrides | None = None
    ) -> RoutedModelBundle:
        ov = overrides or ProviderOverrides()
        provider_name = (ov.provider or self.config.default_provider or "demo").strip().lower()
        if provider_name == "gemini":
            return build_routed_models(
                provider_name="gemini",
                fast_model=ov.model or self.config.gemini_fast_model,
                reasoning_model=ov.reasoning_model or self.config.gemini_reasoning_model,
                api_key=ov.api_key or self.config.gemini_api_key,
                use_vertex_ai=self.config.use_vertex_ai,
            )
        if provider_name == "openai":
            return build_routed_models(
                provider_name="openai",
                fast_model=ov.model or self.config.openai_fast_model,
                reasoning_model=ov.reasoning_model or self.config.openai_reasoning_model,
                api_key=ov.api_key or self.config.openai_api_key,
                base_url=ov.base_url or self.config.openai_base_url,
            )
        return build_routed_models(provider_name="demo")

    def resolve_adk_model(self, overrides: ProviderOverrides | None = None):
        bundle = self.resolve_routed_models(overrides)
        return bundle.fast_model, bundle.provider, bundle.supports_google_search

    def is_running(self, session_id: str) -> bool:
        with self._active_lock:
            return session_id in self._active_sessions

    def start_generation_async(
        self,
        session_id: str,
        *,
        overrides: ProviderOverrides | None = None,
        resume_from_outline: bool = False,
        outline_feedback: str = "",
        updated_outline: dict[str, Any] | None = None,
    ) -> bool:
        with self._active_lock:
            if session_id in self._active_sessions:
                return False
            self._active_sessions.add(session_id)

        def _worker() -> None:
            try:
                self.run_pipeline(
                    session_id,
                    overrides=overrides,
                    resume_from_outline=resume_from_outline,
                    outline_feedback=outline_feedback,
                    updated_outline=updated_outline,
                )
            finally:
                with self._active_lock:
                    self._active_sessions.discard(session_id)

        thread = threading.Thread(target=_worker, daemon=True, name=f"adk-blog-{session_id}")
        thread.start()
        return True

    def _emit(self, session_id: str, event_type: str, payload: dict[str, Any]) -> None:
        self.events.publish(session_id, event_type, {"session_id": session_id, **payload})

    def _base_state(self, session: dict[str, Any]) -> dict[str, Any]:
        voice = session.get("voice_profile")
        voice_guidelines = (
            f"{voice['name']} — {voice['guidelines']}"
            if voice
            else session.get("tone", "Clear, authoritative, and practical")
        )
        research = session.get("research") or {}
        db_str = str(self.storage.db_path)
        return {
            "topic": session["topic"],
            "audience": session["audience"],
            "blog_type": session["blog_type"],
            "target_words": session["target_words"],
            "voice_profile_id": session.get("voice_profile_id") or "executive-thought-leader",
            "voice_guidelines": voice_guidelines,
            "keywords": session.get("keywords", ""),
            "notes": session.get("notes", ""),
            "outline_feedback": "",
            "research_brief": research.get("summary", ""),
            "strategy": json.dumps(session["strategy"], indent=2)
            if session.get("strategy")
            else "",
            "outline": json.dumps(session["outline"], indent=2)
            if session.get("outline")
            else "",
            "draft_metrics": "",
            "temp:db_path": "" if db_str == ":memory:" else db_str,
            "temp:session_id": session["id"],
        }

    def run_pipeline(
        self,
        session_id: str,
        *,
        overrides: ProviderOverrides | None = None,
        resume_from_outline: bool = False,
        outline_feedback: str = "",
        updated_outline: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run (or resume) the Google ADK blog writer workflow synchronously."""
        return asyncio.run(
            self._run_pipeline_async(
                session_id,
                overrides=overrides,
                resume_from_outline=resume_from_outline,
                outline_feedback=outline_feedback,
                updated_outline=updated_outline,
            )
        )

    async def _run_pipeline_async(
        self,
        session_id: str,
        *,
        overrides: ProviderOverrides | None = None,
        resume_from_outline: bool = False,
        outline_feedback: str = "",
        updated_outline: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        session = self.storage.get_session(session_id)
        if not session:
            raise ValueError(f"Session '{session_id}' not found.")

        try:
            models = self.resolve_routed_models(overrides)
        except LLMError as exc:
            self.storage.update_session(
                session_id, status="error", current_stage="", error_message=str(exc)
            )
            self._emit(session_id, "error", {"error": str(exc)})
            raise

        target_words = int(session.get("target_words", 1200))
        blog_type = str(session.get("blog_type", ""))
        routing_map = models.routing_summary(target_words=target_words, blog_type=blog_type)

        with traced_span(
            "blog.pipeline.run",
            {
                "session.id": session_id,
                "pipeline.resume": resume_from_outline,
                "pipeline.pause_for_outline": bool(session.get("pause_for_outline")),
                "gen_ai.provider": models.provider,
                "gen_ai.model.fast": models.fast_model.model,
                "gen_ai.model.reasoning": models.reasoning_model.model,
                "blog.target_words": target_words,
                "blog.type": blog_type,
            },
        ):
            trace_id = current_trace_id()
            logger.info(
                "Starting Google ADK blog production pipeline",
                extra={
                    "session_id": session_id,
                    "resume": resume_from_outline,
                    "provider": models.provider,
                    "model_routing": routing_map,
                },
            )
            self.storage.update_session(
                session_id,
                status="running",
                error_message="",
                provider=models.provider,
                model=f"{models.fast_model.model} / {models.reasoning_model.model}",
            )

            stage_start_times: dict[str, float] = {}
            stage_tool_calls: dict[str, list[str]] = {}

            def _before_agent(callback_context: Any) -> None:
                agent_name = getattr(callback_context, "agent_name", "")
                stage_key, label = AGENT_TO_STAGE.get(agent_name, (agent_name, agent_name))
                stage_start_times[agent_name] = time.monotonic()
                stage_tool_calls[agent_name] = []
                routed_model, routed_tier = models.model_for_stage(
                    agent_name, target_words=target_words, blog_type=blog_type
                )
                logger.info(
                    "ADK agent stage started",
                    extra={
                        "session_id": session_id,
                        "stage": stage_key,
                        "agent": agent_name,
                        "model": routed_model.model,
                        "model_tier": routed_tier,
                    },
                )
                self.storage.update_session(session_id, current_stage=stage_key)
                self._emit(
                    session_id,
                    "stage_start",
                    {
                        "stage": stage_key,
                        "label": label,
                        "model": routed_model.model,
                        "model_tier": routed_tier,
                        "trace_id": trace_id,
                    },
                )

            state = self._base_state(session)

            try:
                if not resume_from_outline:
                    self.storage.add_message(
                        session_id,
                        role="user",
                        agent_stage="brief",
                        content=(
                            f"Generate a {session['blog_type']} blog post (~{target_words} words) "
                            f"on: **{session['topic']}** for *{session['audience']}*"
                            + (" (grounded with Google Search)." if models.supports_google_search else ".")
                        ),
                        metadata={
                            "keywords": session["keywords"],
                            "notes": redact_pii(session["notes"]),
                            "google_search": models.supports_google_search,
                            "model_routing": routing_map,
                        },
                    )
                    if session.get("pause_for_outline"):
                        workflow = build_planning_workflow(
                            models,
                            enable_google_search=models.supports_google_search,
                            target_words=target_words,
                            blog_type=blog_type,
                            before_callback=_before_agent,
                        )
                    else:
                        workflow = build_full_blog_workflow(
                            models,
                            enable_google_search=models.supports_google_search,
                            target_words=target_words,
                            blog_type=blog_type,
                            before_callback=_before_agent,
                        )
                    trigger_text = f"Execute the Automated Blog Writer pipeline for topic: {session['topic']}"
                else:
                    if updated_outline is not None:
                        self.storage.update_session(
                            session_id,
                            outline_json=updated_outline,
                            title=updated_outline.get("selected_title") or session["title"],
                        )
                        state["outline"] = json.dumps(updated_outline, indent=2)
                    if outline_feedback.strip():
                        state["outline_feedback"] = outline_feedback.strip()
                        self.storage.add_message(
                            session_id,
                            role="user",
                            agent_stage="architect",
                            content=f"Outline revision feedback: {outline_feedback.strip()}",
                        )
                    else:
                        self.storage.add_message(
                            session_id,
                            role="user",
                            agent_stage="architect",
                            content="Approved outline — proceed to drafting, quality critique, and SEO polish.",
                        )
                    workflow = build_production_workflow(
                        models,
                        include_outline_revision=bool(outline_feedback.strip()),
                        target_words=target_words,
                        blog_type=blog_type,
                        before_callback=_before_agent,
                    )
                    trigger_text = "Proceed from the approved outline to draft, critique, and polish the blog post."

                adk_session_service = InMemorySessionService()
                adk_session = await adk_session_service.create_session(
                    app_name=APP_NAME,
                    user_id=DEFAULT_USER_ID,
                    session_id=f"{session_id}-{int(time.time() * 1000)}",
                    state=state,
                )
                runner = Runner(
                    agent=workflow,
                    app_name=APP_NAME,
                    session_service=adk_session_service,
                )
                new_message = types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=trigger_text)],
                )

                latest_critique: dict[str, Any] = {}
                latest_draft_md = ""
                latest_draft_title = session["title"]
                latest_strategy_kw = (
                    (session.get("strategy") or {}).get("primary_keyword") or session["topic"]
                )

                async for event in runner.run_async(
                    user_id=DEFAULT_USER_ID,
                    session_id=adk_session.id,
                    new_message=new_message,
                ):
                    node_name = _event_node_name(event)
                    text = _event_text(event)
                    prompt_toks, comp_toks = _event_usage(event)
                    grounding = extract_grounding_metadata(getattr(event, "grounding_metadata", None))
                    node_path = (
                        event.node_info.path
                        if getattr(event, "node_info", None) and getattr(event.node_info, "path", None)
                        else str(getattr(event, "author", ""))
                    )

                    # Track custom ADK function tool calls emitted by any agent
                    fcs = event.get_function_calls() if hasattr(event, "get_function_calls") else []
                    for fc in fcs or []:
                        fn_name = getattr(fc, "name", "")
                        if fn_name:
                            stage_tool_calls.setdefault(node_name, []).append(fn_name)

                    if text or fcs or grounding["sources"] or grounding["search_queries"]:
                        self.storage.record_adk_event(
                            session_id=session_id,
                            invocation_id=str(getattr(event, "invocation_id", "") or ""),
                            author=str(getattr(event, "author", "") or node_name),
                            node_path=node_path,
                            text_preview=redact_pii(text)
                            if text
                            else f"tool_calls={[getattr(f, 'name', '') for f in fcs]}",
                            grounding=grounding,
                            usage={
                                "prompt_tokens": prompt_toks,
                                "completion_tokens": comp_toks,
                                "trace_id": trace_id,
                            },
                        )

                    if node_name not in AGENT_TO_STAGE or not text:
                        continue

                    stage_key, _ = AGENT_TO_STAGE[node_name]
                    started = stage_start_times.get(node_name)
                    duration_ms = int((time.monotonic() - started) * 1000) if started else 0
                    routed_model, routed_tier = models.model_for_stage(
                        node_name, target_words=target_words, blog_type=blog_type
                    )
                    tools_used = list(stage_tool_calls.get(node_name, []))
                    if node_name == "research_agent" and models.supports_google_search:
                        tools_used = ["google_search"] + tools_used

                    with traced_span(
                        f"adk.stage.{stage_key}",
                        {
                            "session.id": session_id,
                            "gen_ai.agent": node_name,
                            "gen_ai.request.model": routed_model.model,
                            "gen_ai.routing.tier": routed_tier,
                            "gen_ai.usage.input_tokens": prompt_toks,
                            "gen_ai.usage.output_tokens": comp_toks,
                            "stage.duration_ms": duration_ms,
                            "google_search.source_count": len(grounding["sources"]),
                            "adk.tools_invoked": ",".join(tools_used),
                        },
                    ):
                        if node_name == "research_agent":
                            current_session = self.storage.get_session(session_id)
                            merged_research = _merge_research(
                                current_session.get("research") if current_session else None,
                                summary=text,
                                grounding=grounding,
                            )
                            self.storage.update_session(session_id, research_json=merged_research)
                            run = self.storage.record_agent_run(
                                session_id=session_id,
                                stage="research",
                                status="completed",
                                input_summary=redact_pii(f"Google Search research for: {session['topic']}"),
                                output={
                                    "summary": redact_pii(text),
                                    "search_queries": grounding["search_queries"],
                                    "source_count": len(grounding["sources"]),
                                },
                                grounding=grounding,
                                provider=models.provider,
                                model=routed_model.model,
                                model_tier=routed_tier,
                                trace_id=trace_id,
                                tool_calls=tools_used,
                                prompt_tokens=prompt_toks,
                                completion_tokens=comp_toks,
                                duration_ms=duration_ms,
                            )
                            self._emit(session_id, "stage_complete", {"stage": "research", "run": run})
                            source_lines = "\n".join(
                                f"- {src['title']}" for src in grounding["sources"][:4]
                            )
                            query_str = ", ".join(f"`{q}`" for q in grounding["search_queries"][:3])
                            msg = self.storage.add_message(
                                session_id,
                                role="assistant",
                                agent_stage="research",
                                content=(
                                    f"**Stage 1 — Google Search Research Complete** *(tier: `{routed_tier}` · `{routed_model.model}`)*\n\n"
                                    + (f"- **Queries**: {query_str}\n" if query_str else "")
                                    + (
                                        f"- **Grounded Sources ({len(grounding['sources'])})**:\n{source_lines}"
                                        if source_lines
                                        else "- Research brief synthesized for downstream agents."
                                    )
                                ),
                                metadata={"grounding": grounding, "model_tier": routed_tier, "trace_id": trace_id},
                            )
                            self._emit(session_id, "message", {"message": msg})

                        elif node_name == "strategist_agent":
                            strategy_model = EditorialStrategyOutput.model_validate(
                                parse_json_response(text)
                            )
                            strategy = strategy_model.model_dump()
                            latest_strategy_kw = strategy["primary_keyword"]
                            self.storage.update_session(
                                session_id,
                                strategy_json=strategy,
                                title=strategy["working_title"],
                            )
                            run = self.storage.record_agent_run(
                                session_id=session_id,
                                stage="strategist",
                                status="completed",
                                input_summary=redact_pii(f"Topic + Web Research Brief ({session['audience']})"),
                                output=redact_structure(strategy),
                                provider=models.provider,
                                model=routed_model.model,
                                model_tier=routed_tier,
                                trace_id=trace_id,
                                tool_calls=tools_used,
                                prompt_tokens=prompt_toks,
                                completion_tokens=comp_toks,
                                duration_ms=duration_ms,
                            )
                            self._emit(session_id, "stage_complete", {"stage": "strategist", "run": run})
                            msg = self.storage.add_message(
                                session_id,
                                role="assistant",
                                agent_stage="strategist",
                                content=(
                                    f"**Stage 2 — Editorial Strategy Ready** *(tier: `{routed_tier}` · `{routed_model.model}`)*\n\n"
                                    f"- **Working Title**: {strategy['working_title']}\n"
                                    f"- **Core Thesis**: {strategy['core_thesis']}\n"
                                    f"- **Primary Keyword**: `{strategy['primary_keyword']}`"
                                ),
                                metadata={"strategy": strategy, "model_tier": routed_tier, "trace_id": trace_id},
                            )
                            self._emit(session_id, "message", {"message": msg})

                        elif node_name == "architect_agent":
                            outline_model = BlogOutlineOutput.model_validate(
                                parse_json_response(text)
                            )
                            outline = outline_model.model_dump()
                            latest_draft_title = outline["selected_title"]
                            self.storage.update_session(
                                session_id,
                                outline_json=outline,
                                title=latest_draft_title,
                            )
                            run = self.storage.record_agent_run(
                                session_id=session_id,
                                stage="architect",
                                status="completed",
                                input_summary="Strategy + Research -> Schema-Validated Section Blueprint",
                                output=redact_structure(outline),
                                provider=models.provider,
                                model=routed_model.model,
                                model_tier=routed_tier,
                                trace_id=trace_id,
                                tool_calls=tools_used,
                                prompt_tokens=prompt_toks,
                                completion_tokens=comp_toks,
                                duration_ms=duration_ms,
                            )
                            self._emit(session_id, "stage_complete", {"stage": "architect", "run": run})
                            section_bullets = "\n".join(
                                f"{i + 1}. **{s['heading']}** (~{s['word_budget']}w) — {s['goal']}"
                                for i, s in enumerate(outline["sections"])
                            )
                            msg = self.storage.add_message(
                                session_id,
                                role="assistant",
                                agent_stage="architect",
                                content=(
                                    f"**Stage 3 — Outline Blueprint Ready** *(tier: `{routed_tier}` · `{routed_model.model}`)*\n\n"
                                    f"**Headline**: {latest_draft_title}\n\n"
                                    f"{section_bullets}"
                                ),
                                metadata={"outline": outline, "model_tier": routed_tier, "trace_id": trace_id},
                            )
                            self._emit(session_id, "message", {"message": msg})

                        elif node_name == "writer_agent":
                            latest_draft_md = self._clean_markdown(text)
                            latest_draft_title = self._extract_h1(latest_draft_md) or latest_draft_title
                            run = self.storage.record_agent_run(
                                session_id=session_id,
                                stage="writer",
                                status="completed",
                                input_summary="Long-form grounded Markdown drafting with custom editorial tools",
                                output={
                                    "title": latest_draft_title,
                                    "word_count": len(latest_draft_md.split()),
                                    "tools_invoked": tools_used,
                                },
                                provider=models.provider,
                                model=routed_model.model,
                                model_tier=routed_tier,
                                trace_id=trace_id,
                                tool_calls=tools_used,
                                prompt_tokens=prompt_toks,
                                completion_tokens=comp_toks,
                                duration_ms=duration_ms,
                            )
                            draft_v1 = self.storage.save_draft(
                                session_id=session_id,
                                title=latest_draft_title,
                                markdown_content=latest_draft_md,
                                change_summary="Initial Google Search-grounded draft from ADK Reasoning Writer Agent",
                            )
                            self._emit(session_id, "stage_complete", {"stage": "writer", "run": run})
                            self._emit(session_id, "draft_saved", {"draft": draft_v1})
                            tools_note = (
                                f" (tools used: {', '.join(f'`{t}`' for t in tools_used)})"
                                if tools_used
                                else ""
                            )
                            msg = self.storage.add_message(
                                session_id,
                                role="assistant",
                                agent_stage="writer",
                                content=(
                                    f"**Stage 4 — Draft v{draft_v1['version']} Completed** "
                                    f"*(tier: `{routed_tier}` · `{routed_model.model}`)* — "
                                    f"{draft_v1['word_count']} words{tools_note}. Handing off to Quality Critic..."
                                ),
                                metadata={
                                    "draft_version": draft_v1["version"],
                                    "word_count": draft_v1["word_count"],
                                    "tools_used": tools_used,
                                    "model_tier": routed_tier,
                                    "trace_id": trace_id,
                                },
                            )
                            self._emit(session_id, "message", {"message": msg})

                        elif node_name == "critic_agent":
                            critique_model = QualityCritiqueOutput.model_validate(
                                parse_json_response(text)
                            )
                            latest_critique = critique_model.model_dump()
                            run = self.storage.record_agent_run(
                                session_id=session_id,
                                stage="critic",
                                status="completed",
                                input_summary="Schema-validated 6-dimension editorial quality & grounding audit",
                                output=redact_structure(latest_critique),
                                provider=models.provider,
                                model=routed_model.model,
                                model_tier=routed_tier,
                                trace_id=trace_id,
                                tool_calls=tools_used,
                                prompt_tokens=prompt_toks,
                                completion_tokens=comp_toks,
                                duration_ms=duration_ms,
                            )
                            self._emit(session_id, "stage_complete", {"stage": "critic", "run": run})
                            directives_md = "\n".join(
                                f"- {d}" for d in latest_critique["revision_directives"]
                            )
                            msg = self.storage.add_message(
                                session_id,
                                role="assistant",
                                agent_stage="critic",
                                content=(
                                    f"**Stage 5 — Quality Audit Score: {latest_critique['overall_score']}/100** "
                                    f"*(tier: `{routed_tier}` · `{routed_model.model}`)*\n\n"
                                    f"Revision directives sent to Managing Editor Agent:\n{directives_md}"
                                ),
                                metadata={"critique": latest_critique, "model_tier": routed_tier, "trace_id": trace_id},
                            )
                            self._emit(session_id, "message", {"message": msg})

                        elif node_name == "editor_agent":
                            bundle_model = PolishedBlogBundleOutput.model_validate(
                                parse_json_response(text)
                            )
                            bundle = bundle_model.model_dump()
                            final_md = self._clean_markdown(bundle["polished_markdown"])
                            final_title = (
                                bundle["final_title"]
                                or self._extract_h1(final_md)
                                or latest_draft_title
                            )
                            updated_quality = bundle["updated_quality"]
                            seo_kit = bundle["seo"]
                            seo_check = check_seo_metadata_compliance(
                                meta_title=seo_kit["meta_title"],
                                meta_description=seo_kit["meta_description"],
                                slug=seo_kit["slug"],
                                primary_keyword=latest_strategy_kw,
                            )
                            seo_kit["compliance"] = seo_check
                            social_kit = bundle["social"]
                            change_summary = bundle["change_summary"]

                            run = self.storage.record_agent_run(
                                session_id=session_id,
                                stage="editor",
                                status="completed",
                                input_summary="Schema-validated polish, SEO compliance verification & social kit",
                                output={
                                    "final_title": final_title,
                                    "overall_score": updated_quality["overall_score"],
                                    "seo": seo_kit,
                                },
                                provider=models.provider,
                                model=routed_model.model,
                                model_tier=routed_tier,
                                trace_id=trace_id,
                                tool_calls=["check_seo_metadata_compliance"],
                                prompt_tokens=prompt_toks,
                                completion_tokens=comp_toks,
                                duration_ms=duration_ms,
                            )
                            draft_final = self.storage.save_draft(
                                session_id=session_id,
                                title=final_title,
                                markdown_content=final_md,
                                seo=seo_kit,
                                social=social_kit,
                                quality=updated_quality,
                                change_summary=change_summary,
                            )
                            self.storage.update_session(
                                session_id,
                                status="completed",
                                current_stage="editor",
                                title=final_title,
                                quality_score=int(round(updated_quality["overall_score"])),
                            )
                            self._emit(session_id, "stage_complete", {"stage": "editor", "run": run})
                            self._emit(session_id, "draft_saved", {"draft": draft_final})
                            msg = self.storage.add_message(
                                session_id,
                                role="assistant",
                                agent_stage="editor",
                                content=(
                                    f"**Stage 6 — Polished Draft v{draft_final['version']} Ready!** "
                                    f"*(tier: `{routed_tier}` · `{routed_model.model}`)*\n\n"
                                    f"- **Quality Score**: {updated_quality['overall_score']}/100 "
                                    f"(up from {latest_critique.get('overall_score', 0)}/100)\n"
                                    f"- **Length**: {draft_final['word_count']} words "
                                    f"(~{seo_kit.get('estimated_read_minutes', max(2, round(draft_final['word_count'] / 220)))} min read)\n"
                                    f"- **SEO Compliance**: {'Passed' if seo_check.get('is_compliant') else 'Warnings flagged'}\n"
                                    f"- **Improvements**: {change_summary}"
                                ),
                                metadata={
                                    "draft_version": draft_final["version"],
                                    "quality_score": updated_quality["overall_score"],
                                    "model_tier": routed_tier,
                                    "trace_id": trace_id,
                                },
                            )
                            self._emit(session_id, "message", {"message": msg})

                if not resume_from_outline and session.get("pause_for_outline"):
                    paused = self.storage.update_session(
                        session_id,
                        status="awaiting_outline",
                        current_stage="architect",
                    )
                    self._emit(
                        session_id,
                        "awaiting_outline",
                        {
                            "outline": paused.get("outline") if paused else None,
                            "strategy": paused.get("strategy") if paused else None,
                            "research": paused.get("research") if paused else None,
                        },
                    )
                    return paused  # type: ignore[return-value]

                final_session = self.storage.get_session(session_id)
                assert final_session is not None
                logger.info(
                    "Google ADK blog pipeline completed",
                    extra={
                        "session_id": session_id,
                        "quality_score": final_session.get("quality_score"),
                        "draft_count": len(final_session.get("drafts", [])),
                    },
                )
                self._emit(
                    session_id,
                    "completed",
                    {"session": final_session, "draft": final_session.get("latest_draft")},
                )
                return final_session

            except Exception as exc:
                safe_err = redact_pii(str(exc))
                curr = self.storage.get_session(session_id)
                curr_stage = (curr.get("current_stage") if curr else "") or "pipeline"
                logger.error(
                    "Google ADK blog pipeline failed",
                    extra={"session_id": session_id, "stage": curr_stage, "error": safe_err},
                )
                self.storage.record_agent_run(
                    session_id=session_id,
                    stage=curr_stage,
                    status="error",
                    input_summary="ADK workflow execution failed",
                    output={},
                    provider=models.provider,
                    model=models.fast_model.model,
                    trace_id=trace_id,
                    error_message=safe_err,
                )
                self.storage.update_session(
                    session_id,
                    status="error",
                    error_message=safe_err,
                )
                err_msg = self.storage.add_message(
                    session_id,
                    role="system",
                    agent_stage="error",
                    content=f"ADK pipeline paused due to error: {safe_err}",
                )
                self._emit(session_id, "message", {"message": err_msg})
                self._emit(session_id, "error", {"error": safe_err})
                raise

    def chat_refine(
        self,
        session_id: str,
        instruction: str,
        *,
        force_search: bool = False,
        overrides: ProviderOverrides | None = None,
    ) -> dict[str, Any]:
        """Interactive Co-Editor turn routed through an ADK Workflow (with optional Google Search)."""
        return asyncio.run(
            self._chat_refine_async(
                session_id,
                instruction,
                force_search=force_search,
                overrides=overrides,
            )
        )

    async def _chat_refine_async(
        self,
        session_id: str,
        instruction: str,
        *,
        force_search: bool = False,
        overrides: ProviderOverrides | None = None,
    ) -> dict[str, Any]:
        session = self.storage.get_session(session_id)
        if not session:
            raise ValueError(f"Session '{session_id}' not found.")

        clean_instruction = instruction.strip()
        if not clean_instruction:
            raise ValueError("Instruction cannot be empty.")

        models = self.resolve_routed_models(overrides)
        with traced_span(
            "blog.chat.refine",
            {
                "session.id": session_id,
                "chat.force_search": force_search,
                "gen_ai.provider": models.provider,
            },
        ):
            trace_id = current_trace_id()
            user_msg = self.storage.add_message(
                session_id,
                role="user",
                agent_stage="chat_refiner",
                content=clean_instruction,
                metadata={"force_search": force_search, "trace_id": trace_id},
            )
            self._emit(session_id, "message", {"message": user_msg})

            latest_draft = session.get("latest_draft")
            history_lines = [
                f"{m['role'].upper()}: {m['content'][:450]}"
                for m in session.get("messages", [])[-8:]
            ]
            state = self._base_state(session)
            state.update({
                "current_title": latest_draft["title"] if latest_draft else session["title"],
                "draft_markdown": latest_draft["markdown_content"] if latest_draft else "",
                "chat_history": "\n".join(history_lines),
                "user_instruction": clean_instruction,
                "force_web_search": bool(force_search),
                "chat_research": "",
            })

            stage_start_times: dict[str, float] = {}

            def _before_cb(callback_context: Any) -> None:
                stage_start_times[getattr(callback_context, "agent_name", "")] = time.monotonic()

            workflow = build_chat_refinement_workflow(
                models,
                enable_google_search=models.supports_google_search,
                before_callback=_before_cb,
            )
            svc = InMemorySessionService()
            adk_sess = await svc.create_session(
                app_name=APP_NAME,
                user_id=DEFAULT_USER_ID,
                session_id=f"{session_id}-chat-{int(time.time() * 1000)}",
                state=state,
            )
            runner = Runner(agent=workflow, app_name=APP_NAME, session_service=svc)
            msg_content = types.Content(
                role="user",
                parts=[types.Part.from_text(text=clean_instruction)],
            )

            search_grounding: dict[str, Any] = {"search_queries": [], "sources": []}
            editor_raw = ""
            editor_tokens = (0, 0)
            editor_duration = 0
            used_google_search = False

            async for event in runner.run_async(
                user_id=DEFAULT_USER_ID,
                session_id=adk_sess.id,
                new_message=msg_content,
            ):
                node_name = _event_node_name(event)
                text = _event_text(event)
                p_tok, c_tok = _event_usage(event)
                grounding = extract_grounding_metadata(getattr(event, "grounding_metadata", None))
                node_path = (
                    event.node_info.path
                    if getattr(event, "node_info", None) and getattr(event.node_info, "path", None)
                    else str(getattr(event, "author", ""))
                )

                if text or grounding["sources"] or grounding["search_queries"]:
                    self.storage.record_adk_event(
                        session_id=session_id,
                        invocation_id=str(getattr(event, "invocation_id", "") or ""),
                        author=str(getattr(event, "author", "") or node_name),
                        node_path=node_path,
                        text_preview=redact_pii(text),
                        grounding=grounding,
                        usage={"prompt_tokens": p_tok, "completion_tokens": c_tok, "trace_id": trace_id},
                    )

                if node_name == "chat_search_agent" and text:
                    used_google_search = True
                    search_grounding = grounding
                    started = stage_start_times.get(node_name)
                    dur = int((time.monotonic() - started) * 1000) if started else 0
                    search_model, search_tier = models.model_for_stage("chat_search_agent")
                    curr = self.storage.get_session(session_id)
                    merged_research = _merge_research(
                        curr.get("research") if curr else None,
                        summary=f"### Co-Editor Search Findings ({clean_instruction[:70]})\n{text}",
                        grounding=grounding,
                    )
                    self.storage.update_session(session_id, research_json=merged_research)
                    self.storage.record_agent_run(
                        session_id=session_id,
                        stage="chat_search",
                        status="completed",
                        input_summary=redact_pii(f"Google Search lookup: {clean_instruction[:140]}"),
                        output={"findings": redact_pii(text), "source_count": len(grounding["sources"])},
                        grounding=grounding,
                        provider=models.provider,
                        model=search_model.model,
                        model_tier=search_tier,
                        trace_id=trace_id,
                        tool_calls=["google_search"],
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        duration_ms=dur,
                    )
                elif node_name == "chat_editor_agent" and text:
                    editor_raw = text
                    editor_tokens = (p_tok, c_tok)
                    started = stage_start_times.get(node_name)
                    editor_duration = int((time.monotonic() - started) * 1000) if started else 0

            parsed_model = ChatRefinementOutput.model_validate(parse_json_response(editor_raw))
            parsed = parsed_model.model_dump()
            reply_text = parsed["assistant_reply"].strip()
            should_update = bool(parsed["update_draft"]) and bool(
                parsed["updated_markdown"].strip()
            )

            new_draft = None
            if should_update:
                updated_md = self._clean_markdown(parsed["updated_markdown"])
                updated_title = (
                    parsed["updated_title"].strip()
                    or self._extract_h1(updated_md)
                    or (latest_draft["title"] if latest_draft else session["title"])
                )
                seo = dict(latest_draft.get("seo") or {}) if latest_draft else {}
                social = (
                    parsed["updated_social"]
                    or (dict(latest_draft.get("social") or {}) if latest_draft else {})
                )
                quality = dict(latest_draft.get("quality") or {}) if latest_draft else {}
                new_draft = self.storage.save_draft(
                    session_id=session_id,
                    title=updated_title,
                    markdown_content=updated_md,
                    seo=seo,
                    social=social,
                    quality=quality,
                    change_summary=(parsed["change_summary"] or f"Chat edit: {clean_instruction[:64]}"),
                )
                self._emit(session_id, "draft_saved", {"draft": new_draft})

            editor_model, editor_tier = models.model_for_stage("chat_editor_agent")
            run = self.storage.record_agent_run(
                session_id=session_id,
                stage="chat_refiner",
                status="completed",
                input_summary=redact_pii(clean_instruction[:180]),
                output={
                    "updated_draft": should_update,
                    "new_version": new_draft["version"] if new_draft else None,
                    "used_google_search": used_google_search,
                },
                grounding=search_grounding,
                provider=models.provider,
                model=editor_model.model,
                model_tier=editor_tier,
                trace_id=trace_id,
                prompt_tokens=editor_tokens[0],
                completion_tokens=editor_tokens[1],
                duration_ms=editor_duration,
            )
            assistant_msg = self.storage.add_message(
                session_id,
                role="assistant",
                agent_stage="chat_refiner",
                content=reply_text,
                metadata={
                    "updated_draft": should_update,
                    "draft_version": new_draft["version"] if new_draft else None,
                    "used_google_search": used_google_search,
                    "grounding": search_grounding,
                    "trace_id": trace_id,
                },
            )
            self._emit(session_id, "message", {"message": assistant_msg})
            return {
                "user_message": user_msg,
                "assistant_message": assistant_msg,
                "draft": new_draft,
                "run": run,
                "used_google_search": used_google_search,
                "grounding": search_grounding,
                "trace_id": trace_id,
            }

    def audit_latest_draft(
        self,
        session_id: str,
        *,
        overrides: ProviderOverrides | None = None,
    ) -> dict[str, Any]:
        """Re-run the ADK Quality Critic Agent (reasoning tier) on the latest draft."""
        return asyncio.run(self._audit_latest_draft_async(session_id, overrides=overrides))

    async def _audit_latest_draft_async(
        self,
        session_id: str,
        *,
        overrides: ProviderOverrides | None = None,
    ) -> dict[str, Any]:
        session = self.storage.get_session(session_id)
        if not session or not session.get("latest_draft"):
            raise ValueError("No draft available to audit.")
        models = self.resolve_routed_models(overrides)
        latest = session["latest_draft"]

        with traced_span("blog.audit.rescore", {"session.id": session_id}):
            trace_id = current_trace_id()
            state = self._base_state(session)
            state["draft_markdown"] = latest["markdown_content"]

            t0 = time.monotonic()
            critic_model, critic_tier = models.model_for_stage("critic_agent")
            critic = create_critic_agent(critic_model)
            svc = InMemorySessionService()
            adk_sess = await svc.create_session(
                app_name=APP_NAME,
                user_id=DEFAULT_USER_ID,
                session_id=f"{session_id}-audit-{int(time.time() * 1000)}",
                state=state,
            )
            runner = Runner(agent=critic, app_name=APP_NAME, session_service=svc)
            msg_content = types.Content(
                role="user", parts=[types.Part.from_text(text="Audit this draft now.")]
            )

            raw_text = ""
            p_tok = c_tok = 0
            async for event in runner.run_async(
                user_id=DEFAULT_USER_ID,
                session_id=adk_sess.id,
                new_message=msg_content,
            ):
                txt = _event_text(event)
                if txt:
                    raw_text = txt
                    p_tok, c_tok = _event_usage(event)

            critique = QualityCritiqueOutput.model_validate(
                parse_json_response(raw_text)
            ).model_dump()
            duration_ms = int((time.monotonic() - t0) * 1000)
            score = int(round(critique["overall_score"]))

            self.storage.record_agent_run(
                session_id=session_id,
                stage="critic",
                status="completed",
                input_summary=f"ADK Quality Re-Audit of Draft v{latest['version']}",
                output=critique,
                provider=models.provider,
                model=critic_model.model,
                model_tier=critic_tier,
                trace_id=trace_id,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                duration_ms=duration_ms,
            )
            self.storage.update_session(session_id, quality_score=score)
            new_draft = self.storage.save_draft(
                session_id=session_id,
                title=latest["title"],
                markdown_content=latest["markdown_content"],
                seo=latest.get("seo") or {},
                social=latest.get("social") or {},
                quality=critique,
                change_summary=f"ADK Quality re-audit scored {score}/100",
            )
            msg = self.storage.add_message(
                session_id,
                role="assistant",
                agent_stage="critic",
                content=(
                    f"**ADK Quality Re-Audit Complete: {score}/100** *(tier: `{critic_tier}` · `{critic_model.model}`)*\n\n"
                    + "\n".join(f"- {d}" for d in critique["revision_directives"])
                ),
                metadata={"critique": critique, "trace_id": trace_id},
            )
            self._emit(session_id, "message", {"message": msg})
            self._emit(session_id, "draft_saved", {"draft": new_draft})
            return {"critique": critique, "draft": new_draft, "message": msg, "trace_id": trace_id}

    def start_batch_async(
        self,
        *,
        name: str,
        topics: list[str],
        audience: str,
        blog_type: str,
        tone: str,
        voice_profile_id: str | None,
        target_words: int,
        overrides: ProviderOverrides | None = None,
    ) -> dict[str, Any]:
        """Queue and execute multiple blog sessions sequentially via Google ADK."""
        clean_topics = [t.strip() for t in topics if t.strip()]
        if not clean_topics:
            raise ValueError("Provide at least one blog topic.")

        models = self.resolve_routed_models(overrides)
        session_ids: list[str] = []
        for topic in clean_topics:
            sess = self.storage.create_session(
                topic=topic,
                audience=audience,
                blog_type=blog_type,
                tone=tone,
                voice_profile_id=voice_profile_id,
                target_words=target_words,
                pause_for_outline=False,
                provider=models.provider,
                model=f"{models.fast_model.model} / {models.reasoning_model.model}",
            )
            session_ids.append(sess["id"])

        batch = self.storage.create_batch_job(name=name, session_ids=session_ids)

        def _batch_worker() -> None:
            completed = 0
            failed = 0
            for sid in session_ids:
                with self._active_lock:
                    self._active_sessions.add(sid)
                try:
                    self.run_pipeline(sid, overrides=overrides)
                    completed += 1
                except Exception:
                    failed += 1
                finally:
                    with self._active_lock:
                        self._active_sessions.discard(sid)
                updated = self.storage.update_batch_job(
                    batch["id"],
                    completed_items=completed,
                    failed_items=failed,
                )
                self.events.publish("global", "batch_update", {"batch": updated})

            final_status = "completed" if failed == 0 else ("partial" if completed > 0 else "failed")
            updated = self.storage.update_batch_job(
                batch["id"],
                status=final_status,
                completed_items=completed,
                failed_items=failed,
            )
            self.events.publish("global", "batch_update", {"batch": updated})

        threading.Thread(
            target=_batch_worker, daemon=True, name=f"adk-batch-{batch['id']}"
        ).start()
        return batch

    @staticmethod
    def _clean_markdown(text: str) -> str:
        cleaned = (text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:markdown|md)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        return cleaned.strip()

    @staticmethod
    def _extract_h1(markdown: str) -> str:
        for line in markdown.splitlines():
            if line.startswith("# "):
                return line[2:].strip()
        return ""


# ----------------------------------------------------------------------
# Export Helpers
# ----------------------------------------------------------------------
def export_session_markdown(session: dict[str, Any], version: int | None = None) -> tuple[str, str]:
    drafts = session.get("drafts") or []
    draft = None
    if version is not None:
        draft = next((d for d in drafts if d["version"] == version), None)
    if not draft and drafts:
        draft = drafts[-1]
    if not draft:
        raise ValueError("No draft available to export.")

    seo = draft.get("seo") or {}
    slug = (
        seo.get("slug")
        or re.sub(r"[^a-z0-9]+", "-", draft["title"].lower()).strip("-")
        or "blog-post"
    )
    tags = seo.get("tags") or []
    sources = (session.get("research") or {}).get("sources") or []
    frontmatter = [
        "---",
        f'title: "{draft["title"].replace(chr(34), chr(39))}"',
        f'slug: "{slug}"',
        f'description: "{(seo.get("meta_description") or "").replace(chr(34), chr(39))}"',
        f"tags: {json.dumps(tags)}",
        f"quality_score: {draft.get('quality', {}).get('overall_score', session.get('quality_score') or '')}",
        f"version: {draft['version']}",
        f"grounded_sources: {len(sources)}",
        f'updated_at: "{draft["created_at"]}"',
        "---",
        "",
    ]
    body = draft["markdown_content"]
    if sources:
        refs = "\n".join(f"- [{s['title']}]({s['url']})" for s in sources)
        body = f"{body}\n\n## References & Grounded Sources\n\n{refs}"
    return f"{slug}-v{draft['version']}.md", "\n".join(frontmatter) + body + "\n"


def _simple_md_to_html(md: str) -> str:
    """Minimal safe Markdown-to-HTML converter for standalone HTML export."""
    lines = md.splitlines()
    out: list[str] = []
    in_list = False
    in_table = False

    def inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2" target="_blank" rel="noopener">\1</a>', s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
        return s

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_list:
                out.append("</ul>")
                in_list = False
            if in_table:
                out.append("</tbody></table>")
                in_table = False
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= {"-", ":", " "} for c in cells):
                continue
            if not in_table:
                out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</tbody></table>")
            in_table = False

        if stripped.startswith("- ") or stripped.startswith("* "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            item_txt = stripped[2:]
            item_txt = re.sub(r"^\[ \]\s*", "☐ ", item_txt)
            item_txt = re.sub(r"^\[x\]\s*", "☑ ", item_txt, flags=re.IGNORECASE)
            out.append(f"<li>{inline(item_txt)}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False

        if stripped.startswith("### "):
            out.append(f"<h3>{inline(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            out.append(f"<h2>{inline(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            out.append(f"<h1>{inline(stripped[2:])}</h1>")
        elif stripped.startswith("> "):
            out.append(f"<blockquote><p>{inline(stripped[2:])}</p></blockquote>")
        else:
            out.append(f"<p>{inline(stripped)}</p>")

    if in_list:
        out.append("</ul>")
    if in_table:
        out.append("</tbody></table>")
    return "\n".join(out)


def export_session_html(session: dict[str, Any], version: int | None = None) -> tuple[str, str]:
    filename_md, md_with_frontmatter = export_session_markdown(session, version=version)
    drafts = session.get("drafts") or []
    draft = (
        next((d for d in drafts if d["version"] == version), None)
        if version is not None
        else (drafts[-1] if drafts else None)
    )
    assert draft is not None
    seo = draft.get("seo") or {}
    body_md = md_with_frontmatter.split("---\n", 2)[-1].strip()
    body_html = _simple_md_to_html(body_md)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(seo.get("meta_title") or draft["title"])}</title>
  <meta name="description" content="{html.escape(seo.get("meta_description") or "")}" />
  <style>
    body {{ font-family: Georgia, 'Times New Roman', serif; max-width: 740px; margin: 48px auto; padding: 0 24px; line-height: 1.75; color: #1c1917; background: #faf9f6; }}
    h1, h2, h3 {{ font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif; letter-spacing: -0.02em; color: #111; }}
    h1 {{ font-size: 2.2rem; line-height: 1.2; margin-bottom: 1.2rem; }}
    h2 {{ font-size: 1.45rem; margin-top: 2.2rem; border-bottom: 1px solid #e7e5e0; padding-bottom: 0.4rem; }}
    blockquote {{ border-left: 3px solid #0f5132; margin: 1.5rem 0; padding: 0.6rem 1.2rem; background: #f2f0ea; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1.5rem 0; font-family: -apple-system, sans-serif; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #dcd8cf; padding: 10px 12px; text-align: left; }}
    th {{ background: #f2f0ea; }}
    code {{ background: #efece6; padding: 2px 6px; border-radius: 4px; font-size: 0.9em; }}
    a {{ color: #0f5132; }}
  </style>
</head>
<body>
  <article>{body_html}</article>
</body>
</html>
"""
    return filename_md.replace(".md", ".html"), doc
