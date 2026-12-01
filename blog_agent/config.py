"""Configuration management for the Google ADK Automated Blog Writer Agent."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


def load_dotenv(env_path: Path | None = None) -> None:
    """Lightweight .env file loader (does not overwrite already-set env vars)."""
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
    """Runtime settings for the server, SQLite database, and Google ADK models."""

    host: str = "0.0.0.0"
    port: int = 8090
    db_path: Path = Path("data/blog_agent.db")
    static_dir: Path = Path(__file__).resolve().parent.parent / "static"
    default_provider: str = "demo"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    use_vertex_ai: bool = False
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    @classmethod
    def from_env(cls, root_dir: Path | None = None) -> "AppConfig":
        base = root_dir or Path(__file__).resolve().parent.parent
        load_dotenv(base / ".env")
        load_dotenv(base / "blog_agent" / ".env")

        gemini_key = (
            os.environ.get("GOOGLE_API_KEY", "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
        )
        use_vertex = (
            os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE", "").strip().upper() == "TRUE"
            or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().upper() == "TRUE"
        )
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        configured_provider = os.environ.get("BLOG_AGENT_PROVIDER", "").strip().lower()

        if configured_provider in ("gemini", "openai", "demo"):
            provider = configured_provider
        elif gemini_key or use_vertex:
            provider = "gemini"
        elif openai_key:
            provider = "openai"
        else:
            provider = "demo"

        db_raw = os.environ.get("BLOG_AGENT_DB", "").strip()
        db_path = Path(db_raw) if db_raw else (base / "data" / "blog_agent.db")
        if not db_path.is_absolute():
            db_path = base / db_path

        port = int(os.environ.get("BLOG_AGENT_PORT", "8090"))
        host = os.environ.get("BLOG_AGENT_HOST", "0.0.0.0")

        return cls(
            host=host,
            port=port,
            db_path=db_path,
            static_dir=base / "static",
            default_provider=provider,
            gemini_api_key=gemini_key,
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip(),
            use_vertex_ai=use_vertex,
            openai_api_key=openai_key,
            openai_base_url=os.environ.get(
                "OPENAI_BASE_URL", "https://api.openai.com/v1"
            ).strip(),
            openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip(),
        )
