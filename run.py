#!/usr/bin/env python3
"""CLI entrypoint for the Automated Blog Writer Agent web studio."""

from __future__ import annotations

import argparse
from pathlib import Path
import socket
import sys

from blog_agent.config import AppConfig
from blog_agent.server import create_server


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated Blog Writer Agent — Editorial Studio Server"
    )
    parser.add_argument("--host", default=None, help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default: 8090)")
    parser.add_argument("--db", default=None, help="SQLite database file path")
    args = parser.parse_args()

    cfg = AppConfig.from_env(Path(__file__).resolve().parent)
    if args.host or args.port or args.db:
        cfg = AppConfig(
            host=args.host or cfg.host,
            port=args.port or cfg.port,
            db_path=Path(args.db) if args.db else cfg.db_path,
            static_dir=cfg.static_dir,
            default_provider=cfg.default_provider,
            gemini_api_key=cfg.gemini_api_key,
            gemini_model=cfg.gemini_model,
            openai_api_key=cfg.openai_api_key,
            openai_base_url=cfg.openai_base_url,
            openai_model=cfg.openai_model,
        )

    server = create_server(cfg)
    hostname = socket.gethostname()
    print(f"Automated Blog Writer Agent running at:")
    print(f"  Local:   http://localhost:{cfg.port}")
    print(f"  Network: http://{hostname}:{cfg.port}")
    print(f"  Provider: {cfg.default_provider} | SQLite DB: {cfg.db_path}")
    sys.stdout.flush()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Automated Blog Writer Agent...")
    finally:
        server.server_close()
        server.storage.close()


if __name__ == "__main__":
    main()
