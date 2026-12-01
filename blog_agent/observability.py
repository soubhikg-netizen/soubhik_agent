"""Observability pillar: structured JSON logging, OpenTelemetry distributed tracing, and PII redaction."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
import re
import sys
import threading
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Status, StatusCode, Tracer

# ----------------------------------------------------------------------
# PII & Credential Redaction Engine
# ----------------------------------------------------------------------
_REDACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    # Cloud & LLM API keys / PATs / OAuth tokens
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bsk-[A-Za-z0-9\-_]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bya29\.[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_OAUTH_TOKEN]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*\b"), "Bearer [REDACTED_TOKEN]"),
    # Email addresses
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    # US Social Security Numbers
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    # Payment card numbers (13-19 digits with optional dashes or spaces)
    (re.compile(r"\b(?:\d[ -]*?){13,19}\b"), "[REDACTED_CARD]"),
    # International / US phone numbers
    (
        re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
        ),
        "[REDACTED_PHONE]",
    ),
)

_SENSITIVE_KEY_MARKERS = (
    "api_key",
    "secret",
    "token",
    "password",
    "authorization",
    "github_pat",
    "access_token",
)
_NON_SENSITIVE_SUFFIXES = ("_source", "_name", "_enabled", "_id", "_count")


def redact_pii(text: str) -> str:
    """Scrub emails, phone numbers, SSNs, card numbers, and API credentials from free text."""
    if not text:
        return text
    scrubbed = text
    for pattern, replacement in _REDACTION_RULES:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


def redact_structure(value: Any, *, key_name: str = "") -> Any:
    """Recursively redact PII and secret values inside dicts, lists, and strings."""
    lower_key = key_name.lower()
    if (
        lower_key
        and not lower_key.endswith(_NON_SENSITIVE_SUFFIXES)
        and any(marker in lower_key for marker in _SENSITIVE_KEY_MARKERS)
    ):
        return "[REDACTED_SECRET]"
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, dict):
        return {str(k): redact_structure(v, key_name=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_structure(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_structure(item) for item in value)
    return value


# ----------------------------------------------------------------------
# Structured JSON Logging (with automatic OpenTelemetry trace correlation & PII scrubbing)
# ----------------------------------------------------------------------
_STANDARD_LOG_ATTRS = frozenset({
    "name",
    "msg",
    "args",
    "levelname",
    "levelno",
    "pathname",
    "filename",
    "module",
    "exc_info",
    "exc_text",
    "stack_info",
    "lineno",
    "funcName",
    "created",
    "msecs",
    "relativeCreated",
    "thread",
    "threadName",
    "processName",
    "process",
    "taskName",
    "message",
})


class StructuredJsonFormatter(logging.Formatter):
    """Formats every log record as a single PII-redacted JSON object with trace correlation."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": redact_pii(record.getMessage()),
        }

        span = trace.get_current_span()
        ctx = span.get_span_context() if span is not None else None
        if ctx is not None and ctx.is_valid:
            payload["trace_id"] = format(ctx.trace_id, "032x")
            payload["span_id"] = format(ctx.span_id, "016x")

        extras: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key not in _STANDARD_LOG_ATTRS and not key.startswith("_"):
                extras[key] = redact_structure(value, key_name=key)
        if extras:
            payload["fields"] = extras

        if record.exc_info:
            payload["exception"] = redact_pii(self.formatException(record.exc_info))

        return json.dumps(payload, ensure_ascii=False, default=str)


_LOGGING_LOCK = threading.Lock()
_LOGGING_CONFIGURED = False


def configure_logging(level: str | None = None) -> None:
    """Configure root structured JSON logging for the application."""
    global _LOGGING_CONFIGURED
    lvl_name = (level or os.environ.get("LOG_LEVEL", "INFO")).strip().upper()
    lvl = getattr(logging, lvl_name, logging.INFO)
    with _LOGGING_LOCK:
        root_logger = logging.getLogger("blog_agent")
        root_logger.setLevel(lvl)
        if not _LOGGING_CONFIGURED:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(StructuredJsonFormatter())
            root_logger.handlers.clear()
            root_logger.addHandler(handler)
            root_logger.propagate = False
            _LOGGING_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a structured logger scoped under `blog_agent`."""
    if not _LOGGING_CONFIGURED:
        configure_logging()
    scoped = name if name.startswith("blog_agent") else f"blog_agent.{name}"
    return logging.getLogger(scoped)


# ----------------------------------------------------------------------
# OpenTelemetry Distributed Tracing
# ----------------------------------------------------------------------
_OTEL_LOCK = threading.Lock()
_OTEL_INITIALIZED = False
_IN_MEMORY_EXPORTER: InMemorySpanExporter | None = None
_TRACER_PROVIDER: TracerProvider | None = None


def init_telemetry(
    *,
    service_name: str = "soubhik-blog-agent",
    service_version: str = "3.0.0",
    otlp_endpoint: str = "",
    console_export: bool = False,
) -> TracerProvider:
    """Initialize OpenTelemetry TracerProvider with in-memory, optional console, and OTLP exporters."""
    global _OTEL_INITIALIZED, _IN_MEMORY_EXPORTER, _TRACER_PROVIDER
    with _OTEL_LOCK:
        if _OTEL_INITIALIZED and _TRACER_PROVIDER is not None:
            return _TRACER_PROVIDER

        resource = Resource.create({
            "service.name": service_name or os.environ.get("OTEL_SERVICE_NAME", "soubhik-blog-agent"),
            "service.version": service_version,
            "deployment.environment": os.environ.get("APP_ENV", "development"),
        })
        provider = TracerProvider(resource=resource)

        # Always attach in-memory span exporter for observability diagnostics & automated tests
        mem_exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(mem_exporter))
        _IN_MEMORY_EXPORTER = mem_exporter

        if console_export or os.environ.get("OTEL_CONSOLE_EXPORT", "").lower() == "true":
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

        endpoint = (otlp_endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")).strip()
        if endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )

                provider.add_span_processor(
                    BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
                )
            except ImportError:
                get_logger("observability").warning(
                    "OTEL_EXPORTER_OTLP_ENDPOINT configured but opentelemetry-exporter-otlp is not installed",
                    extra={"otel_endpoint": endpoint},
                )

        trace.set_tracer_provider(provider)
        _TRACER_PROVIDER = provider
        _OTEL_INITIALIZED = True
        return provider


def get_tracer(name: str = "blog_agent") -> Tracer:
    if not _OTEL_INITIALIZED:
        init_telemetry()
    return trace.get_tracer(name)


def current_trace_id() -> str:
    """Return the 32-char hex OpenTelemetry trace_id of the active span, or empty string."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span is not None else None
    if ctx is not None and ctx.is_valid:
        return format(ctx.trace_id, "032x")
    return ""


def get_recorded_spans(limit: int = 50) -> list[dict[str, Any]]:
    """Return serialized snapshots of recently finished OpenTelemetry spans."""
    if _IN_MEMORY_EXPORTER is None:
        return []
    spans: tuple[ReadableSpan, ...] = _IN_MEMORY_EXPORTER.get_finished_spans()
    out: list[dict[str, Any]] = []
    for sp in spans[-limit:]:
        ctx = sp.context
        parent_id = format(sp.parent.span_id, "016x") if sp.parent else None
        duration_ms = (
            round((sp.end_time - sp.start_time) / 1_000_000.0, 2)
            if sp.end_time and sp.start_time
            else 0.0
        )
        out.append({
            "name": sp.name,
            "trace_id": format(ctx.trace_id, "032x") if ctx else "",
            "span_id": format(ctx.span_id, "016x") if ctx else "",
            "parent_span_id": parent_id,
            "status": sp.status.status_code.name if sp.status else "UNSET",
            "duration_ms": duration_ms,
            "attributes": redact_structure(dict(sp.attributes or {})),
        })
    return out


def clear_recorded_spans() -> None:
    if _IN_MEMORY_EXPORTER is not None:
        _IN_MEMORY_EXPORTER.clear()


@contextmanager
def traced_span(
    name: str, attributes: dict[str, Any] | None = None
) -> Iterator[trace.Span]:
    """Context manager creating a PII-safe OpenTelemetry span with automatic error status tracking."""
    tracer = get_tracer("blog_agent")
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for key, val in attributes.items():
                if val is None:
                    continue
                if isinstance(val, (bool, int, float)):
                    span.set_attribute(key, val)
                else:
                    span.set_attribute(key, redact_pii(str(val)))
        try:
            yield span
            span.set_status(Status(StatusCode.OK))
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, redact_pii(str(exc))))
            span.set_attribute("error.type", type(exc).__name__)
            span.set_attribute("error.message", redact_pii(str(exc)))
            raise
