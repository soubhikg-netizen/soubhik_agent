"""Secure credential resolution via Google Cloud Secret Manager, mounted secret files, or dev env."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from blog_agent.observability import get_logger, traced_span

logger = get_logger(__name__)


@dataclass(frozen=True)
class ResolvedSecret:
    """Resolved credential value along with its non-sensitive provenance metadata."""

    value: str
    source: str  # "gcp_secret_manager" | "secret_file" | "env" | "unset"
    secret_name: str = ""


class SecretManagerResolver:
    """Loads credentials securely from Google Cloud Secret Manager with safe local fallbacks.

    Resolution order:
      1. Google Cloud Secret Manager (when ``gcp_project_id`` and ``secret_name`` are set and
         ``enable_secret_manager=True``), using either ``google-cloud-secret-manager`` SDK
         or the Secret Manager v1 REST API authenticated via GCP ADC (``google.auth``).
      2. Mounted secret file path (``<ENV_VAR>_FILE``, standard on Cloud Run / GKE).
      3. Environment variable fallback (for local development).
    """

    def __init__(
        self,
        *,
        gcp_project_id: str = "",
        enable_secret_manager: bool = False,
        cache_ttl_seconds: int = 300,
    ) -> None:
        self.gcp_project_id = gcp_project_id.strip()
        self.enable_secret_manager = enable_secret_manager
        self.cache_ttl_seconds = cache_ttl_seconds
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, ResolvedSecret]] = {}

    def resolve(
        self,
        *,
        env_var_names: tuple[str, ...],
        secret_name: str = "",
        secret_version: str = "latest",
    ) -> ResolvedSecret:
        cache_key = f"{secret_name}:{secret_version}:{','.join(env_var_names)}"
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached and cached[0] > now:
                return cached[1]

        resolved = self._resolve_uncached(
            env_var_names=env_var_names,
            secret_name=secret_name,
            secret_version=secret_version,
        )
        with self._lock:
            self._cache[cache_key] = (now + self.cache_ttl_seconds, resolved)
        return resolved

    def _resolve_uncached(
        self,
        *,
        env_var_names: tuple[str, ...],
        secret_name: str,
        secret_version: str,
    ) -> ResolvedSecret:
        # 1. Google Cloud Secret Manager (production path)
        if self.enable_secret_manager and self.gcp_project_id and secret_name.strip():
            with traced_span(
                "secrets.gcp_secret_manager.access",
                {"secret.name": secret_name, "gcp.project": self.gcp_project_id},
            ):
                val = self._fetch_from_gcp_secret_manager(
                    project_id=self.gcp_project_id,
                    secret_name=secret_name.strip(),
                    version=secret_version,
                )
                if val:
                    logger.info(
                        "Credential injected from Google Cloud Secret Manager",
                        extra={"secret_name": secret_name, "source": "gcp_secret_manager"},
                    )
                    return ResolvedSecret(
                        value=val, source="gcp_secret_manager", secret_name=secret_name
                    )

        # 2. Mounted secret file (e.g. Cloud Run / K8s secret volume)
        for env_name in env_var_names:
            file_path = os.environ.get(f"{env_name}_FILE", "").strip()
            if file_path and Path(file_path).is_file():
                val = Path(file_path).read_text(encoding="utf-8").strip()
                if val:
                    logger.info(
                        "Credential loaded from mounted secret file",
                        extra={"env_var": f"{env_name}_FILE", "source": "secret_file"},
                    )
                    return ResolvedSecret(value=val, source="secret_file", secret_name=env_name)

        # 3. Environment variable fallback (local dev / Cloud Run secret_key_ref env injection)
        for env_name in env_var_names:
            val = os.environ.get(env_name, "").strip()
            if val:
                logger.info(
                    "Credential loaded from runtime environment",
                    extra={"env_var": env_name, "source": "env"},
                )
                return ResolvedSecret(value=val, source="env", secret_name=env_name)

        return ResolvedSecret(value="", source="unset", secret_name=secret_name)

    def _fetch_from_gcp_secret_manager(
        self, *, project_id: str, secret_name: str, version: str = "latest"
    ) -> str:
        resource_name = f"projects/{project_id}/secrets/{secret_name}/versions/{version}"

        # Prefer official SDK when installed
        try:
            from google.cloud import secretmanager  # type: ignore[import-not-found]

            client = secretmanager.SecretManagerServiceClient()
            response = client.access_secret_version(request={"name": resource_name})
            return response.payload.data.decode("utf-8").strip()
        except ImportError:
            pass
        except Exception as exc:
            logger.warning(
                "Secret Manager SDK lookup failed; attempting REST fallback",
                extra={"secret_name": secret_name, "error": str(exc)},
            )

        # Direct REST API fallback authenticated with google.auth ADC
        try:
            import google.auth
            from google.auth.transport.requests import Request as GoogleAuthRequest

            creds, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            creds.refresh(GoogleAuthRequest())
            if not creds.token:
                return ""
            url = f"https://secretmanager.googleapis.com/v1/{resource_name}:access"
            req = urllib.request.Request(
                url,
                headers={"Authorization": f"Bearer {creds.token}"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            encoded = (body.get("payload") or {}).get("data") or ""
            return base64.b64decode(encoded).decode("utf-8").strip() if encoded else ""
        except (ImportError, urllib.error.URLError, Exception) as exc:
            logger.warning(
                "Google Cloud Secret Manager access unavailable; falling back to local secret resolution",
                extra={"secret_name": secret_name, "error": str(exc)},
            )
            return ""
