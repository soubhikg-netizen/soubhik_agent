#!/usr/bin/env python3
"""CLI entrypoint for the Google ADK Automated Blog Writer Agent Editorial Studio."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import socket

import google.adk as adk

from blog_agent.config import AppConfig
from blog_agent.observability import configure_logging, get_logger, init_telemetry
from blog_agent.server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated Blog Writer Agent (Google ADK + Google Search) — Editorial Studio Server"
    )
    parser.add_argument("--host", default=None, help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default: 8090)")
    parser.add_argument("--db", default=None, help="SQLite database file path")
    args = parser.parse_args()

    cfg = AppConfig.from_env(Path(__file__).resolve().parent)
    if args.host or args.port or args.db:
        cfg = replace(
            cfg,
            host=args.host or cfg.host,
            port=args.port or cfg.port,
            db_path=Path(args.db) if args.db else cfg.db_path,
        )

    configure_logging(cfg.log_level)
    init_telemetry(
        service_name=cfg.otel_service_name,
        otlp_endpoint=cfg.otel_endpoint,
        console_export=cfg.otel_console_export,
    )
    logger = get_logger("server")
    server = create_server(cfg)
    hostname = socket.gethostname()

    logger.info(
        "Automated Blog Writer Agent server started",
        extra={
            "framework": "google-adk",
            "adk_version": getattr(adk, "__version__", "unknown"),
            "local_url": f"http://localhost:{cfg.port}",
            "network_url": f"http://{hostname}:{cfg.port}",
            "provider": cfg.default_provider,
            "fast_model": cfg.gemini_fast_model,
            "reasoning_model": cfg.gemini_reasoning_model,
            "secret_source": cfg.gemini_key_source,
            "db_path": str(cfg.db_path),
            "adk_cli_hint": "adk web . | adk run blog_agent",
        },
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Automated Blog Writer Agent shutting down")
    finally:
        server.server_close()
        server.storage.close()


if __name__ == "__main__":
    main()
