"""Configuration management with Secret Manager credential injection and model routing policies."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from blog_agent.secrets import SecretManagerResolver


def load_dotenv(env_path: Path | None = None) -> None:
    """Lightweight .env file loader for local development (never overrides existing env vars)."""
    path = env_path or Path.cwd() / ".env"
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings for server, SQLite storage, Secret Manager, telemetry, and ADK model routing."""

    host: str = "0.0.0.0"
    port: int = 8090
    db_path: Path = Path("data/blog_agent.db")
    static_dir: Path = Path(__file__).resolve().parent.parent / "static"
    default_provider: str = "demo"

    # Credentials & Secret Manager provenance
    gemini_api_key: str = ""
    gemini_key_source: str = "unset"
    openai_api_key: str = ""
    openai_key_source: str = "unset"
    gcp_project_id: str = ""
    secret_manager_enabled: bool = False
    use_vertex_ai: bool = False

    # Strategic tiered model routing defaults (fast tier vs. reasoning tier)
    gemini_model: str = "gemini-2.5-flash"
    gemini_fast_model: str = "gemini-2.5-flash"
    gemini_reasoning_model: str = "gemini-2.5-pro"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    openai_fast_model: str = "gpt-4o-mini"
    openai_reasoning_model: str = "gpt-4o"

    # Observability settings
    log_level: str = "INFO"
    otel_service_name: str = "soubhik-blog-agent"
    otel_endpoint: str = ""
    otel_console_export: bool = False

    @classmethod
    def from_env(cls, root_dir: Path | None = None) -> "AppConfig":
        base = root_dir or Path(__file__).resolve().parent.parent
        load_dotenv(base / ".env")
        load_dotenv(base / "blog_agent" / ".env")

        gcp_project = (
            os.environ.get("GCP_PROJECT_ID", "").strip()
            or os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
        )
        sm_enabled = (
            os.environ.get("SECRET_MANAGER_ENABLED", "").strip().lower() in ("1", "true", "yes")
        )
        resolver = SecretManagerResolver(
            gcp_project_id=gcp_project,
            enable_secret_manager=sm_enabled,
        )

        gemini_secret = resolver.resolve(
            env_var_names=("GOOGLE_API_KEY", "GEMINI_API_KEY"),
            secret_name=os.environ.get("GOOGLE_API_KEY_SECRET_NAME", "google-api-key"),
        )
        openai_secret = resolver.resolve(
            env_var_names=("OPENAI_API_KEY",),
            secret_name=os.environ.get("OPENAI_API_KEY_SECRET_NAME", "openai-api-key"),
        )

        use_vertex = (
            os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE", "").strip().upper() == "TRUE"
            or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().upper() == "TRUE"
        )
        configured_provider = os.environ.get("BLOG_AGENT_PROVIDER", "").strip().lower()

        if configured_provider in ("gemini", "openai", "demo"):
            provider = configured_provider
        elif gemini_secret.value or use_vertex:
            provider = "gemini"
        elif openai_secret.value:
            provider = "openai"
        else:
            provider = "demo"

        db_raw = os.environ.get("BLOG_AGENT_DB", "").strip()
        db_path = Path(db_raw) if db_raw else (base / "data" / "blog_agent.db")
        if not db_path.is_absolute():
            db_path = base / db_path

        gemini_fast = (
            os.environ.get("GEMINI_FAST_MODEL", "").strip()
            or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
        )
        gemini_reasoning = os.environ.get("GEMINI_REASONING_MODEL", "gemini-2.5-pro").strip()
        openai_fast = (
            os.environ.get("OPENAI_FAST_MODEL", "").strip()
            or os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
        )
        openai_reasoning = os.environ.get("OPENAI_REASONING_MODEL", "gpt-4o").strip()

        return cls(
            host=os.environ.get("BLOG_AGENT_HOST", "0.0.0.0"),
            port=int(os.environ.get("BLOG_AGENT_PORT") or os.environ.get("PORT") or "8090"),
            db_path=db_path,
            static_dir=base / "static",
            default_provider=provider,
            gemini_api_key=gemini_secret.value,
            gemini_key_source=gemini_secret.source,
            openai_api_key=openai_secret.value,
            openai_key_source=openai_secret.source,
            gcp_project_id=gcp_project,
            secret_manager_enabled=sm_enabled,
            use_vertex_ai=use_vertex,
            gemini_model=gemini_fast,
            gemini_fast_model=gemini_fast,
            gemini_reasoning_model=gemini_reasoning,
            openai_base_url=os.environ.get(
                "OPENAI_BASE_URL", "https://api.openai.com/v1"
            ).strip(),
            openai_model=openai_fast,
            openai_fast_model=openai_fast,
            openai_reasoning_model=openai_reasoning,
            log_level=os.environ.get("LOG_LEVEL", "INFO").strip().upper(),
            otel_service_name=os.environ.get("OTEL_SERVICE_NAME", "soubhik-blog-agent").strip(),
            otel_endpoint=os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip(),
            otel_console_export=os.environ.get("OTEL_CONSOLE_EXPORT", "").strip().lower() == "true",
        )
