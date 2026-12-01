"""Multi-stage Automated Blog Writer Agent pipeline, interactive refiner, batch runner, and exports."""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
import queue
import re
import threading
from typing import Any

from blog_agent.config import AppConfig
from blog_agent.llm import (
    BaseLLMProvider,
    LLMError,
    build_provider,
    parse_json_response,
)
from blog_agent.prompts import (
    architect_prompts,
    chat_refiner_prompts,
    critic_prompts,
    editor_prompts,
    strategist_prompts,
    writer_prompts,
)
from blog_agent.storage import BlogStorage


PIPELINE_STAGES = [
    ("strategist", "Editorial Strategist"),
    ("architect", "Outline Architect"),
    ("writer", "Long-Form Writer"),
    ("critic", "Quality Critic"),
    ("editor", "Managing Editor & SEO"),
]


@dataclass
class ProviderOverrides:
    provider: str = ""
    model: str = ""
    api_key: str = ""
    base_url: str = ""


class EventBus:
    """Thread-safe in-memory pub/sub for Server-Sent Events (SSE)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[str, list[queue.Queue[dict[str, Any]]]] = {}

    def subscribe(self, channel: str) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=200)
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


class BlogAgentEngine:
    """Coordinates the 5-stage blog writer pipeline, chat co-editor, and batch production."""

    def __init__(self, storage: BlogStorage, config: AppConfig) -> None:
        self.storage = storage
        self.config = config
        self.events = EventBus()
        self._active_sessions: set[str] = set()
        self._active_lock = threading.Lock()

    def resolve_provider(self, overrides: ProviderOverrides | None = None) -> BaseLLMProvider:
        ov = overrides or ProviderOverrides()
        provider_name = (ov.provider or self.config.default_provider or "demo").strip().lower()
        if provider_name == "gemini":
            api_key = ov.api_key or self.config.gemini_api_key
            model = ov.model or self.config.gemini_model
            return build_provider(provider_name="gemini", model=model, api_key=api_key)
        if provider_name == "openai":
            api_key = ov.api_key or self.config.openai_api_key
            model = ov.model or self.config.openai_model
            base_url = ov.base_url or self.config.openai_base_url
            return build_provider(
                provider_name="openai",
                model=model,
                api_key=api_key,
                base_url=base_url,
            )
        return build_provider(provider_name="demo", model=ov.model or "demo-studio-v1")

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

        thread = threading.Thread(target=_worker, daemon=True, name=f"blog-{session_id}")
        thread.start()
        return True

    def _emit(self, session_id: str, event_type: str, payload: dict[str, Any]) -> None:
        payload = {"session_id": session_id, **payload}
        self.events.publish(session_id, event_type, payload)

    def run_pipeline(
        self,
        session_id: str,
        *,
        overrides: ProviderOverrides | None = None,
        resume_from_outline: bool = False,
        outline_feedback: str = "",
        updated_outline: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute (or resume) the 5-stage blog production pipeline synchronously."""
        session = self.storage.get_session(session_id)
        if not session:
            raise ValueError(f"Session '{session_id}' not found.")

        try:
            provider = self.resolve_provider(overrides)
        except LLMError as exc:
            self.storage.update_session(
                session_id,
                status="error",
                current_stage="",
                error_message=str(exc),
            )
            self._emit(session_id, "error", {"error": str(exc)})
            raise

        self.storage.update_session(
            session_id,
            status="running",
            error_message="",
            provider=provider.provider_name,
            model=provider.model,
        )
        voice = session.get("voice_profile")

        try:
            strategy = session.get("strategy")
            outline = updated_outline or session.get("outline")

            if not resume_from_outline:
                self.storage.add_message(
                    session_id,
                    role="user",
                    agent_stage="brief",
                    content=(
                        f"Generate a {session['blog_type']} blog post (~{session['target_words']} words) "
                        f"on: **{session['topic']}** for *{session['audience']}*."
                    ),
                    metadata={"keywords": session["keywords"], "notes": session["notes"]},
                )

                # Stage 1: Strategist
                strategy = self._run_stage_json(
                    session_id=session_id,
                    provider=provider,
                    stage="strategist",
                    label="Editorial Strategist",
                    prompts=strategist_prompts(session, voice),
                    input_summary=f"Topic: {session['topic']} | Audience: {session['audience']}",
                    context={"brief": session, "voice": voice},
                    temperature=0.65,
                )
                self.storage.update_session(
                    session_id,
                    strategy_json=strategy,
                    title=strategy.get("working_title") or session["title"],
                )
                msg = self.storage.add_message(
                    session_id,
                    role="assistant",
                    agent_stage="strategist",
                    content=(
                        f"**Stage 1 — Editorial Strategy Ready**\n\n"
                        f"- **Working Title**: {strategy.get('working_title', session['title'])}\n"
                        f"- **Core Thesis**: {strategy.get('core_thesis', '')}\n"
                        f"- **Primary Keyword**: `{strategy.get('primary_keyword', '')}`\n"
                        f"- **Differentiation**: {strategy.get('differentiation_angle', '')}"
                    ),
                    metadata={"strategy": strategy},
                )
                self._emit(session_id, "message", {"message": msg})

                # Stage 2: Outline Architect
                outline = self._run_stage_json(
                    session_id=session_id,
                    provider=provider,
                    stage="architect",
                    label="Outline Architect",
                    prompts=architect_prompts(session, strategy, voice, feedback=outline_feedback),
                    input_summary=f"Thesis: {strategy.get('core_thesis', '')[:120]}",
                    context={
                        "brief": session,
                        "strategy": strategy,
                        "voice": voice,
                        "feedback": outline_feedback,
                    },
                    temperature=0.65,
                )
                self.storage.update_session(
                    session_id,
                    outline_json=outline,
                    title=outline.get("selected_title") or strategy.get("working_title") or session["title"],
                )
                section_bullets = "\n".join(
                    f"{i + 1}. **{s.get('heading', '')}** (~{s.get('word_budget', 250)} words) — {s.get('goal', '')}"
                    for i, s in enumerate(outline.get("sections", []))
                )
                msg = self.storage.add_message(
                    session_id,
                    role="assistant",
                    agent_stage="architect",
                    content=(
                        f"**Stage 2 — Outline Blueprint Ready**\n\n"
                        f"**Headline**: {outline.get('selected_title', '')}\n\n"
                        f"{section_bullets}"
                    ),
                    metadata={"outline": outline},
                )
                self._emit(session_id, "message", {"message": msg})

                if session.get("pause_for_outline"):
                    self.storage.update_session(
                        session_id,
                        status="awaiting_outline",
                        current_stage="architect",
                    )
                    self._emit(
                        session_id,
                        "awaiting_outline",
                        {"outline": outline, "strategy": strategy},
                    )
                    return self.storage.get_session(session_id)  # type: ignore[return-value]
            else:
                if updated_outline is not None:
                    self.storage.update_session(
                        session_id,
                        outline_json=updated_outline,
                        title=updated_outline.get("selected_title") or session["title"],
                    )
                    outline = updated_outline
                if outline_feedback.strip():
                    self.storage.add_message(
                        session_id,
                        role="user",
                        agent_stage="architect",
                        content=f"Outline revision feedback: {outline_feedback.strip()}",
                    )
                    outline = self._run_stage_json(
                        session_id=session_id,
                        provider=provider,
                        stage="architect",
                        label="Outline Architect (Revised)",
                        prompts=architect_prompts(
                            session, strategy or {}, voice, feedback=outline_feedback
                        ),
                        input_summary=f"Revised outline with feedback: {outline_feedback[:120]}",
                        context={
                            "brief": session,
                            "strategy": strategy or {},
                            "voice": voice,
                            "feedback": outline_feedback,
                        },
                        temperature=0.65,
                    )
                    self.storage.update_session(
                        session_id,
                        outline_json=outline,
                        title=outline.get("selected_title") or session["title"],
                    )
                else:
                    self.storage.add_message(
                        session_id,
                        role="user",
                        agent_stage="architect",
                        content="Approved outline — proceed to drafting, quality critique, and polish.",
                    )

            if not strategy:
                strategy = {"working_title": session["title"], "primary_keyword": session["topic"]}
            if not outline:
                outline = {"selected_title": session["title"], "sections": []}

            # Stage 3: Long-Form Writer
            self._set_stage(session_id, "writer", "Long-Form Writer")
            sys_p, usr_p = writer_prompts(session, strategy, outline, voice)
            writer_resp = provider.generate(
                system_prompt=sys_p,
                user_prompt=usr_p,
                stage="writer",
                expect_json=False,
                temperature=0.72,
                context={
                    "brief": session,
                    "strategy": strategy,
                    "outline": outline,
                    "voice": voice,
                },
            )
            draft_md = self._clean_markdown(writer_resp.text)
            draft_title = self._extract_h1(draft_md) or outline.get("selected_title") or session["title"]
            run_w = self.storage.record_agent_run(
                session_id=session_id,
                stage="writer",
                status="completed",
                input_summary=f"Outline with {len(outline.get('sections', []))} sections",
                output={"title": draft_title, "word_count": len(draft_md.split())},
                provider=writer_resp.provider,
                model=writer_resp.model,
                prompt_tokens=writer_resp.prompt_tokens,
                completion_tokens=writer_resp.completion_tokens,
                duration_ms=writer_resp.duration_ms,
            )
            draft_v1 = self.storage.save_draft(
                session_id=session_id,
                title=draft_title,
                markdown_content=draft_md,
                change_summary="Initial full draft from outline blueprint",
            )
            self._emit(session_id, "stage_complete", {"stage": "writer", "run": run_w})
            self._emit(session_id, "draft_saved", {"draft": draft_v1})
            msg = self.storage.add_message(
                session_id,
                role="assistant",
                agent_stage="writer",
                content=(
                    f"**Stage 3 — Draft v{draft_v1['version']} Completed** "
                    f"({draft_v1['word_count']} words). Passing to the Editorial Quality Critic for rubric audit..."
                ),
                metadata={"draft_version": draft_v1["version"], "word_count": draft_v1["word_count"]},
            )
            self._emit(session_id, "message", {"message": msg})

            # Stage 4: Quality Critic
            critique = self._run_stage_json(
                session_id=session_id,
                provider=provider,
                stage="critic",
                label="Quality Critic",
                prompts=critic_prompts(session, strategy, draft_md, voice),
                input_summary=f"Auditing Draft v{draft_v1['version']} ({draft_v1['word_count']} words)",
                context={
                    "brief": session,
                    "strategy": strategy,
                    "draft_markdown": draft_md,
                    "voice": voice,
                },
                temperature=0.3,
            )
            directives_md = "\n".join(
                f"- {d}" for d in critique.get("revision_directives", [])
            )
            msg = self.storage.add_message(
                session_id,
                role="assistant",
                agent_stage="critic",
                content=(
                    f"**Stage 4 — Quality Audit Score: {critique.get('overall_score', 0)}/100**\n\n"
                    f"Key revision directives sent to Managing Editor:\n{directives_md}"
                ),
                metadata={"critique": critique},
            )
            self._emit(session_id, "message", {"message": msg})

            # Stage 5: Managing Editor & SEO Packager
            polished_bundle = self._run_stage_json(
                session_id=session_id,
                provider=provider,
                stage="editor",
                label="Managing Editor & SEO",
                prompts=editor_prompts(session, strategy, draft_md, critique, voice),
                input_summary=f"Polishing Draft v{draft_v1['version']} with {len(critique.get('revision_directives', []))} directives",
                context={
                    "brief": session,
                    "strategy": strategy,
                    "outline": outline,
                    "draft_markdown": draft_md,
                    "critique": critique,
                    "voice": voice,
                },
                temperature=0.55,
            )
            final_md = self._clean_markdown(
                polished_bundle.get("polished_markdown") or draft_md
            )
            final_title = (
                polished_bundle.get("final_title")
                or self._extract_h1(final_md)
                or draft_title
            )
            updated_quality = polished_bundle.get("updated_quality") or critique
            seo_kit = polished_bundle.get("seo") or {}
            social_kit = polished_bundle.get("social") or {}
            change_summary = (
                polished_bundle.get("change_summary")
                or "Editorial polish applying critic directives + SEO/social kit"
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
                quality_score=int(round(updated_quality.get("overall_score", 0))),
            )
            self._emit(session_id, "draft_saved", {"draft": draft_final})
            msg = self.storage.add_message(
                session_id,
                role="assistant",
                agent_stage="editor",
                content=(
                    f"**Stage 5 — Polished Draft v{draft_final['version']} Ready!**\n\n"
                    f"- **Quality Score**: {updated_quality.get('overall_score', 0)}/100 "
                    f"(up from {critique.get('overall_score', 0)}/100)\n"
                    f"- **Length**: {draft_final['word_count']} words "
                    f"(~{seo_kit.get('estimated_read_minutes', max(2, round(draft_final['word_count'] / 220)))} min read)\n"
                    f"- **Editorial Improvements**: {change_summary}\n\n"
                    f"Use this chat anytime to refine sections, add examples, change tone, or tailor the angle."
                ),
                metadata={
                    "draft_version": draft_final["version"],
                    "quality_score": updated_quality.get("overall_score"),
                },
            )
            self._emit(session_id, "message", {"message": msg})
            final_session = self.storage.get_session(session_id)
            self._emit(
                session_id,
                "completed",
                {
                    "session": final_session,
                    "draft": draft_final,
                },
            )
            return final_session  # type: ignore[return-value]

        except Exception as exc:
            self.storage.record_agent_run(
                session_id=session_id,
                stage=self.storage.get_session(session_id).get("current_stage") or "pipeline",  # type: ignore[union-attr]
                status="error",
                input_summary="Pipeline execution failed",
                output={},
                provider=provider.provider_name,
                model=provider.model,
                error_message=str(exc),
            )
            self.storage.update_session(
                session_id,
                status="error",
                error_message=str(exc),
            )
            err_msg = self.storage.add_message(
                session_id,
                role="system",
                agent_stage="error",
                content=f"Pipeline paused due to error: {exc}",
            )
            self._emit(session_id, "message", {"message": err_msg})
            self._emit(session_id, "error", {"error": str(exc)})
            raise

    def chat_refine(
        self,
        session_id: str,
        instruction: str,
        *,
        overrides: ProviderOverrides | None = None,
    ) -> dict[str, Any]:
        """Interactive chat turn that persists conversation and optionally creates a new draft revision."""
        session = self.storage.get_session(session_id)
        if not session:
            raise ValueError(f"Session '{session_id}' not found.")

        clean_instruction = instruction.strip()
        if not clean_instruction:
            raise ValueError("Instruction cannot be empty.")

        provider = self.resolve_provider(overrides)
        user_msg = self.storage.add_message(
            session_id,
            role="user",
            agent_stage="chat_refiner",
            content=clean_instruction,
        )
        self._emit(session_id, "message", {"message": user_msg})

        latest_draft = session.get("latest_draft")
        sys_p, usr_p = chat_refiner_prompts(
            session,
            latest_draft,
            session.get("messages", []),
            clean_instruction,
        )
        resp = provider.generate(
            system_prompt=sys_p,
            user_prompt=usr_p,
            stage="chat_refiner",
            expect_json=True,
            temperature=0.6,
            context={
                "session": session,
                "current_draft": latest_draft,
                "instruction": clean_instruction,
            },
        )
        parsed = parse_json_response(resp.text)
        reply_text = (parsed.get("assistant_reply") or "Updated your blog draft.").strip()
        should_update = bool(parsed.get("update_draft")) and bool(
            (parsed.get("updated_markdown") or "").strip()
        )

        new_draft = None
        if should_update:
            updated_md = self._clean_markdown(parsed["updated_markdown"])
            updated_title = (
                (parsed.get("updated_title") or "").strip()
                or self._extract_h1(updated_md)
                or (latest_draft["title"] if latest_draft else session["title"])
            )
            seo = dict(latest_draft.get("seo") or {}) if latest_draft else {}
            social = (
                parsed.get("updated_social")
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
                change_summary=(parsed.get("change_summary") or f"Chat edit: {clean_instruction[:64]}"),
            )
            self._emit(session_id, "draft_saved", {"draft": new_draft})

        run = self.storage.record_agent_run(
            session_id=session_id,
            stage="chat_refiner",
            status="completed",
            input_summary=clean_instruction[:180],
            output={
                "updated_draft": should_update,
                "new_version": new_draft["version"] if new_draft else None,
            },
            provider=resp.provider,
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            duration_ms=resp.duration_ms,
        )
        assistant_msg = self.storage.add_message(
            session_id,
            role="assistant",
            agent_stage="chat_refiner",
            content=reply_text,
            metadata={
                "updated_draft": should_update,
                "draft_version": new_draft["version"] if new_draft else None,
            },
        )
        self._emit(session_id, "message", {"message": assistant_msg})
        return {
            "user_message": user_msg,
            "assistant_message": assistant_msg,
            "draft": new_draft,
            "run": run,
        }

    def audit_latest_draft(
        self,
        session_id: str,
        *,
        overrides: ProviderOverrides | None = None,
    ) -> dict[str, Any]:
        """Re-run the Quality Critic on the session's latest draft and persist updated scores."""
        session = self.storage.get_session(session_id)
        if not session or not session.get("latest_draft"):
            raise ValueError("No draft available to audit.")
        provider = self.resolve_provider(overrides)
        latest = session["latest_draft"]
        strategy = session.get("strategy") or {"primary_keyword": session["topic"]}
        critique = self._run_stage_json(
            session_id=session_id,
            provider=provider,
            stage="critic",
            label="Quality Re-Audit",
            prompts=critic_prompts(
                session, strategy, latest["markdown_content"], session.get("voice_profile")
            ),
            input_summary=f"Re-auditing Draft v{latest['version']}",
            context={
                "brief": session,
                "strategy": strategy,
                "draft_markdown": latest["markdown_content"],
                "voice": session.get("voice_profile"),
            },
            temperature=0.3,
        )
        score = int(round(critique.get("overall_score", 0)))
        self.storage.update_session(session_id, quality_score=score)
        new_draft = self.storage.save_draft(
            session_id=session_id,
            title=latest["title"],
            markdown_content=latest["markdown_content"],
            seo=latest.get("seo") or {},
            social=latest.get("social") or {},
            quality=critique,
            change_summary=f"Quality re-audit scored {score}/100",
        )
        msg = self.storage.add_message(
            session_id,
            role="assistant",
            agent_stage="critic",
            content=(
                f"**Quality Re-Audit Complete: {score}/100**\n\n"
                + "\n".join(f"- {d}" for d in critique.get("revision_directives", []))
            ),
            metadata={"critique": critique},
        )
        self._emit(session_id, "message", {"message": msg})
        self._emit(session_id, "draft_saved", {"draft": new_draft})
        return {"critique": critique, "draft": new_draft, "message": msg}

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
        """Queue and execute multiple blog sessions sequentially to scale production."""
        clean_topics = [t.strip() for t in topics if t.strip()]
        if not clean_topics:
            raise ValueError("Provide at least one blog topic.")

        ov = overrides or ProviderOverrides()
        provider_name = ov.provider or self.config.default_provider or "demo"
        model_name = ov.model or (
            self.config.gemini_model
            if provider_name == "gemini"
            else self.config.openai_model
            if provider_name == "openai"
            else "demo-studio-v1"
        )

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
                provider=provider_name,
                model=model_name,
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
            target=_batch_worker, daemon=True, name=f"batch-{batch['id']}"
        ).start()
        return batch

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _set_stage(self, session_id: str, stage: str, label: str) -> None:
        self.storage.update_session(session_id, current_stage=stage)
        self._emit(session_id, "stage_start", {"stage": stage, "label": label})

    def _run_stage_json(
        self,
        *,
        session_id: str,
        provider: BaseLLMProvider,
        stage: str,
        label: str,
        prompts: tuple[str, str],
        input_summary: str,
        context: dict[str, Any],
        temperature: float,
    ) -> dict[str, Any]:
        self._set_stage(session_id, stage, label)
        sys_p, usr_p = prompts
        resp = provider.generate(
            system_prompt=sys_p,
            user_prompt=usr_p,
            stage=stage,
            expect_json=True,
            temperature=temperature,
            context=context,
        )
        parsed = parse_json_response(resp.text)
        run = self.storage.record_agent_run(
            session_id=session_id,
            stage=stage,
            status="completed",
            input_summary=input_summary,
            output=parsed,
            provider=resp.provider,
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            duration_ms=resp.duration_ms,
        )
        self._emit(session_id, "stage_complete", {"stage": stage, "run": run})
        return parsed

    @staticmethod
    def _clean_markdown(text: str) -> str:
        cleaned = text.strip()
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
    slug = seo.get("slug") or re.sub(r"[^a-z0-9]+", "-", draft["title"].lower()).strip("-") or "blog-post"
    tags = seo.get("tags") or []
    frontmatter = [
        "---",
        f'title: "{draft["title"].replace(chr(34), chr(39))}"',
        f'slug: "{slug}"',
        f'description: "{(seo.get("meta_description") or "").replace(chr(34), chr(39))}"',
        f"tags: {json.dumps(tags)}",
        f"quality_score: {draft.get('quality', {}).get('overall_score', session.get('quality_score') or '')}",
        f"version: {draft['version']}",
        f'updated_at: "{draft["created_at"]}"',
        "---",
        "",
    ]
    return f"{slug}-v{draft['version']}.md", "\n".join(frontmatter) + draft["markdown_content"] + "\n"


def _simple_md_to_html(md: str) -> str:
    """Minimal safe Markdown-to-HTML converter for standalone HTML export."""
    lines = md.splitlines()
    out: list[str] = []
    in_list = False
    in_table = False

    def inline(s: str) -> str:
        s = html.escape(s)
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
    filename_md, _ = export_session_markdown(session, version=version)
    drafts = session.get("drafts") or []
    draft = (
        next((d for d in drafts if d["version"] == version), None)
        if version is not None
        else (drafts[-1] if drafts else None)
    )
    assert draft is not None
    seo = draft.get("seo") or {}
    body_html = _simple_md_to_html(draft["markdown_content"])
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
  </style>
</head>
<body>
  <article>{body_html}</article>
</body>
</html>
"""
    return filename_md.replace(".md", ".html"), doc
