"""Threaded HTTP server exposing the Google ADK Blog Agent REST API, SSE streams, telemetry & UI."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import queue
from typing import Any
from urllib.parse import parse_qs, urlparse

import google.adk as adk

from blog_agent.agent import ALL_CUSTOM_TOOLS
from blog_agent.config import AppConfig
from blog_agent.llm import LLMError
from blog_agent.observability import (
    configure_logging,
    get_logger,
    get_recorded_spans,
    init_telemetry,
    redact_pii,
    traced_span,
)
from blog_agent.pipeline import (
    BlogAgentEngine,
    ProviderOverrides,
    export_session_html,
    export_session_markdown,
)
from blog_agent.storage import BlogStorage

logger = get_logger(__name__)
MAX_BODY_BYTES = 5 * 1024 * 1024


class BlogAgentHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        config: AppConfig,
        storage: BlogStorage,
        engine: BlogAgentEngine,
    ) -> None:
        self.config = config
        self.storage = storage
        self.engine = engine
        super().__init__(server_address, BlogAgentRequestHandler)


class BlogAgentRequestHandler(BaseHTTPRequestHandler):
    server: BlogAgentHTTPServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Emit PII-redacted structured JSON access log instead of raw stderr print
        logger.debug(
            "http_access",
            extra={"client": self.address_string(), "request": redact_pii(format % args)},
        )

    # ------------------------------------------------------------------
    # Response helpers
    # ------------------------------------------------------------------
    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        self._send_json({"error": redact_pii(message)}, status=status)

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        *,
        status: int = HTTPStatus.OK,
        filename: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if filename:
            safe_name = filename.replace('"', "")
            self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length_hdr = self.headers.get("Content-Length")
        if not length_hdr:
            return {}
        try:
            length = int(length_hdr)
        except ValueError:
            raise ValueError("Invalid Content-Length header.")
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError("Request body exceeds size limit.")
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object.")
        return parsed

    def _extract_overrides(self, body: dict[str, Any]) -> ProviderOverrides:
        return ProviderOverrides(
            provider=str(body.get("provider") or self.headers.get("X-LLM-Provider") or "").strip(),
            model=str(body.get("model") or self.headers.get("X-LLM-Model") or "").strip(),
            reasoning_model=str(
                body.get("reasoning_model") or self.headers.get("X-LLM-Reasoning-Model") or ""
            ).strip(),
            api_key=str(body.get("api_key") or self.headers.get("X-LLM-Api-Key") or "").strip(),
            base_url=str(body.get("base_url") or self.headers.get("X-LLM-Base-Url") or "").strip(),
        )

    # ------------------------------------------------------------------
    # HTTP method dispatch
    # ------------------------------------------------------------------
    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html", "/api/health") or parsed.path.startswith("/static/"):
            self.send_response(HTTPStatus.OK)
            self.end_headers()
            return
        self.send_response(HTTPStatus.NOT_FOUND)
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self._serve_static("index.html")
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/") :])
            return
        if path == "/api/events":
            self._stream_sse("global")
            return

        parts = [p for p in path.split("/") if p]
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "sessions" and parts[3] == "events":
            if not self.server.storage.get_session(parts[2]):
                self._send_error_json("Session not found.", HTTPStatus.NOT_FOUND)
                return
            self._stream_sse(parts[2])
            return

        with traced_span("http.get", {"http.method": "GET", "http.route": path}):
            if path == "/api/health":
                cfg = self.server.config
                self._send_json({
                    "status": "ok",
                    "framework": "google-adk",
                    "adk_version": getattr(adk, "__version__", "unknown"),
                    "google_search_tool": True,
                    "custom_tools": [fn.__name__ for fn in ALL_CUSTOM_TOOLS],
                    "default_provider": cfg.default_provider,
                    "gemini_model": cfg.gemini_fast_model,
                    "model_routing": {
                        "gemini_fast_model": cfg.gemini_fast_model,
                        "gemini_reasoning_model": cfg.gemini_reasoning_model,
                        "openai_fast_model": cfg.openai_fast_model,
                        "openai_reasoning_model": cfg.openai_reasoning_model,
                    },
                    "secrets": {
                        "secret_manager_enabled": cfg.secret_manager_enabled,
                        "gemini_key_source": cfg.gemini_key_source,
                        "openai_key_source": cfg.openai_key_source,
                    },
                    "observability": {
                        "structured_json_logging": True,
                        "opentelemetry_tracing": True,
                        "pii_redaction": True,
                        "service_name": cfg.otel_service_name,
                    },
                    "use_vertex_ai": cfg.use_vertex_ai,
                    "openai_model": cfg.openai_fast_model,
                    "openai_base_url": cfg.openai_base_url,
                    "has_gemini_key": bool(cfg.gemini_api_key),
                    "has_openai_key": bool(cfg.openai_api_key),
                    "stats": self.server.storage.get_stats(),
                })
                return
            if path == "/api/telemetry/spans":
                self._send_json({"spans": get_recorded_spans(limit=50)})
                return
            if path == "/api/voice-profiles":
                self._send_json({"voice_profiles": self.server.storage.list_voice_profiles()})
                return
            if path == "/api/sessions":
                search = (qs.get("search") or [""])[0]
                status = (qs.get("status") or [""])[0]
                self._send_json({
                    "sessions": self.server.storage.list_sessions(search=search, status=status),
                    "stats": self.server.storage.get_stats(),
                })
                return
            if path == "/api/batches":
                self._send_json({"batches": self.server.storage.list_batch_jobs()})
                return

            if len(parts) >= 3 and parts[0] == "api" and parts[1] == "sessions":
                session_id = parts[2]
                if len(parts) == 3:
                    sess = self.server.storage.get_session(session_id)
                    if not sess:
                        self._send_error_json("Session not found.", HTTPStatus.NOT_FOUND)
                        return
                    self._send_json({"session": sess})
                    return
                if len(parts) == 4 and parts[3] == "export":
                    self._handle_export(session_id, qs)
                    return

            self._send_error_json("Endpoint not found.", HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        with traced_span("http.post", {"http.method": "POST", "http.route": path}):
            try:
                body = self._read_json_body()
            except ValueError as exc:
                self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
                return

            try:
                if path == "/api/voice-profiles":
                    name = str(body.get("name") or "").strip()
                    guidelines = str(body.get("guidelines") or "").strip()
                    if not name or not guidelines:
                        self._send_error_json("Both 'name' and 'guidelines' are required.")
                        return
                    profile = self.server.storage.create_voice_profile(
                        name=name,
                        description=str(body.get("description") or ""),
                        guidelines=guidelines,
                    )
                    self._send_json({"voice_profile": profile}, HTTPStatus.CREATED)
                    return

                if path == "/api/sessions":
                    topic = str(body.get("topic") or "").strip()
                    if not topic:
                        self._send_error_json("'topic' is required.")
                        return
                    overrides = self._extract_overrides(body)
                    routed = self.server.engine.resolve_routed_models(overrides)
                    session = self.server.storage.create_session(
                        topic=topic,
                        title=str(body.get("title") or "").strip() or None,
                        audience=str(body.get("audience") or "Technical leaders and practitioners"),
                        blog_type=str(body.get("blog_type") or "Thought Leadership"),
                        tone=str(body.get("tone") or "Clear, authoritative, and practical"),
                        voice_profile_id=body.get("voice_profile_id") or "executive-thought-leader",
                        target_words=int(body.get("target_words") or 1200),
                        keywords=str(body.get("keywords") or ""),
                        notes=str(body.get("notes") or ""),
                        pause_for_outline=bool(body.get("pause_for_outline", False)),
                        provider=routed.provider,
                        model=f"{routed.fast_model.model} / {routed.reasoning_model.model}",
                    )
                    started = False
                    if body.get("auto_start", True):
                        started = self.server.engine.start_generation_async(
                            session["id"], overrides=overrides
                        )
                    self._send_json(
                        {"session": session, "started": started},
                        HTTPStatus.CREATED,
                    )
                    return

                if path == "/api/batches":
                    topics = body.get("topics") or []
                    if isinstance(topics, str):
                        topics = [t.strip() for t in topics.splitlines() if t.strip()]
                    if not isinstance(topics, list) or not topics:
                        self._send_error_json("Provide at least one blog topic.")
                        return
                    overrides = self._extract_overrides(body)
                    self.server.engine.resolve_routed_models(overrides)
                    batch = self.server.engine.start_batch_async(
                        name=str(body.get("name") or f"Batch ({len(topics)} posts)"),
                        topics=[str(t) for t in topics],
                        audience=str(body.get("audience") or "Technical leaders and practitioners"),
                        blog_type=str(body.get("blog_type") or "Thought Leadership"),
                        tone=str(body.get("tone") or "Clear, authoritative, and practical"),
                        voice_profile_id=body.get("voice_profile_id") or "executive-thought-leader",
                        target_words=int(body.get("target_words") or 1200),
                        overrides=overrides,
                    )
                    self._send_json({"batch": batch}, HTTPStatus.CREATED)
                    return

                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "sessions":
                    session_id, action = parts[2], parts[3]
                    if not self.server.storage.get_session(session_id):
                        self._send_error_json("Session not found.", HTTPStatus.NOT_FOUND)
                        return
                    overrides = self._extract_overrides(body)

                    if action == "generate":
                        self.server.engine.resolve_routed_models(overrides)
                        started = self.server.engine.start_generation_async(
                            session_id, overrides=overrides
                        )
                        if not started:
                            self._send_error_json(
                                "Pipeline is already running for this session.",
                                HTTPStatus.CONFLICT,
                            )
                            return
                        self._send_json({"started": True, "session_id": session_id}, HTTPStatus.ACCEPTED)
                        return

                    if action == "approve-outline":
                        self.server.engine.resolve_routed_models(overrides)
                        started = self.server.engine.start_generation_async(
                            session_id,
                            overrides=overrides,
                            resume_from_outline=True,
                            outline_feedback=str(body.get("feedback") or ""),
                            updated_outline=body.get("outline") if isinstance(body.get("outline"), dict) else None,
                        )
                        if not started:
                            self._send_error_json(
                                "Pipeline is already running for this session.",
                                HTTPStatus.CONFLICT,
                            )
                            return
                        self._send_json({"started": True, "session_id": session_id}, HTTPStatus.ACCEPTED)
                        return

                    if action == "chat":
                        instruction = str(body.get("message") or "").strip()
                        if not instruction:
                            self._send_error_json("'message' is required.")
                            return
                        result = self.server.engine.chat_refine(
                            session_id,
                            instruction,
                            force_search=bool(body.get("use_search", False)),
                            overrides=overrides,
                        )
                        self._send_json(result)
                        return

                    if action == "drafts":
                        markdown = str(body.get("markdown_content") or "").strip()
                        if not markdown:
                            self._send_error_json("'markdown_content' cannot be empty.")
                            return
                        latest = self.server.storage.get_latest_draft(session_id)
                        title = (
                            str(body.get("title") or "").strip()
                            or (latest["title"] if latest else "Untitled Blog Post")
                        )
                        draft = self.server.storage.save_draft(
                            session_id=session_id,
                            title=title,
                            markdown_content=markdown,
                            seo=(latest.get("seo") if latest else {}),
                            social=(latest.get("social") if latest else {}),
                            quality=(latest.get("quality") if latest else {}),
                            change_summary=str(body.get("change_summary") or "Manual editorial edit"),
                        )
                        self.server.storage.add_message(
                            session_id,
                            role="user",
                            agent_stage="manual_edit",
                            content=f"Saved manual edits as Draft v{draft['version']} ({draft['word_count']} words).",
                        )
                        self._send_json({"draft": draft}, HTTPStatus.CREATED)
                        return

                    if action == "audit":
                        result = self.server.engine.audit_latest_draft(
                            session_id, overrides=overrides
                        )
                        self._send_json(result)
                        return

                self._send_error_json("Endpoint not found.", HTTPStatus.NOT_FOUND)
            except LLMError as exc:
                self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
            except ValueError as exc:
                self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                logger.exception("Unhandled HTTP POST error", extra={"route": path})
                self._send_error_json(f"Server error: {exc}", HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_PATCH(self) -> None:
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        with traced_span("http.patch", {"http.method": "PATCH", "http.route": parsed.path}):
            try:
                body = self._read_json_body()
            except ValueError as exc:
                self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
                return

            if len(parts) == 3 and parts[0] == "api" and parts[1] == "sessions":
                session_id = parts[2]
                updated = self.server.storage.update_session(session_id, **body)
                if not updated:
                    self._send_error_json("Session not found.", HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"session": updated})
                return

            self._send_error_json("Endpoint not found.", HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        with traced_span("http.delete", {"http.method": "DELETE", "http.route": parsed.path}):
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "sessions":
                deleted = self.server.storage.delete_session(parts[2])
                if not deleted:
                    self._send_error_json("Session not found.", HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"deleted": True})
                return
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "voice-profiles":
                deleted = self.server.storage.delete_voice_profile(parts[2])
                if not deleted:
                    self._send_error_json(
                        "Voice profile not found or is a default preset.",
                        HTTPStatus.BAD_REQUEST,
                    )
                    return
                self._send_json({"deleted": True})
                return
            self._send_error_json("Endpoint not found.", HTTPStatus.NOT_FOUND)

    # ------------------------------------------------------------------
    # Static files, Export & SSE streaming
    # ------------------------------------------------------------------
    def _serve_static(self, rel_path: str) -> None:
        static_root = self.server.config.static_dir.resolve()
        target = (static_root / rel_path.lstrip("/")).resolve()
        if not target.is_relative_to(static_root) or not target.is_file():
            self._send_error_json("Static asset not found.", HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        content_type = ctype or "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type += "; charset=utf-8"
        self._send_bytes(target.read_bytes(), content_type)

    def _handle_export(self, session_id: str, qs: dict[str, list[str]]) -> None:
        session = self.server.storage.get_session(session_id)
        if not session:
            self._send_error_json("Session not found.", HTTPStatus.NOT_FOUND)
            return
        fmt = (qs.get("format") or ["md"])[0].lower()
        ver_raw = (qs.get("version") or [""])[0]
        version = int(ver_raw) if ver_raw.isdigit() else None

        try:
            if fmt == "json":
                payload = json.dumps(session, indent=2, ensure_ascii=False).encode("utf-8")
                self._send_bytes(
                    payload,
                    "application/json; charset=utf-8",
                    filename=f"blog-session-{session_id}.json",
                )
                return
            if fmt == "html":
                filename, doc = export_session_html(session, version=version)
                self._send_bytes(
                    doc.encode("utf-8"),
                    "text/html; charset=utf-8",
                    filename=filename,
                )
                return
            filename, md = export_session_markdown(session, version=version)
            self._send_bytes(
                md.encode("utf-8"),
                "text/markdown; charset=utf-8",
                filename=filename,
            )
        except ValueError as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)

    def _stream_sse(self, channel: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        sub_q = self.server.engine.events.subscribe(channel)
        try:
            self.wfile.write(b"event: connected\ndata: {\"status\":\"connected\"}\n\n")
            self.wfile.flush()
            while True:
                try:
                    event = sub_q.get(timeout=15.0)
                    chunk = (
                        f"event: {event['type']}\n"
                        f"data: {json.dumps(event['data'], ensure_ascii=False)}\n\n"
                    ).encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.server.engine.events.unsubscribe(channel, sub_q)


def create_server(config: AppConfig | None = None) -> BlogAgentHTTPServer:
    cfg = config or AppConfig.from_env()
    configure_logging(cfg.log_level)
    init_telemetry(
        service_name=cfg.otel_service_name,
        otlp_endpoint=cfg.otel_endpoint,
        console_export=cfg.otel_console_export,
    )
    storage = BlogStorage(cfg.db_path)
    engine = BlogAgentEngine(storage=storage, config=cfg)
    return BlogAgentHTTPServer((cfg.host, cfg.port), config=cfg, storage=storage, engine=engine)
