#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.gui import ensure_native_arm64

ensure_native_arm64()

import logging

from dotenv import load_dotenv

from src.gui import LocalAgentBackend, RemoteAgentBackend, launch_gui

LOGGER = logging.getLogger("mtg.app")


def _env_path() -> Path:
    return Path(os.getenv("APP_ENV_FILE", ".env"))


def _configure_logging() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def _project_root() -> Path | None:
    root = os.getenv("MTG_PROJECT_ROOT", "").strip()
    return Path(root) if root else None


def _notify_failure(message: str) -> None:
    if os.getenv("MTG_QUIET") != "1":
        return
    try:
        import subprocess

        escaped = message.replace("\\", "\\\\").replace('"', '\\"')
        subprocess.run(
            [
                "/usr/bin/osascript",
                "-e",
                f'display alert "Niv-Quizzet" message "{escaped}" as critical',
            ],
            check=False,
        )
    except Exception:
        pass


def main() -> None:
    _configure_logging()
    root = _project_root()
    if root is not None:
        os.chdir(root)
    load_dotenv(_env_path())

    if sys.platform != "darwin" and not os.getenv("DISPLAY"):
        raise SystemExit(
            "No DISPLAY found. Tkinter needs a desktop session.\n"
            "Run: ./scripts/start.sh"
        )

    api_url = os.getenv("MTG_API_URL", "").strip()
    if api_url:
        backend = RemoteAgentBackend(api_url)
        try:
            health = backend.health()
            LOGGER.info("Connected to remote API: %s", health)
        except Exception as exc:
            raise SystemExit(
                f"Cannot reach API at {api_url}.\n"
                "Start the Docker backend with: ./scripts/start.sh\n"
                f"Details: {exc}"
            ) from exc
        launch_gui(backend)
        return

    from src.agent import MTGVoiceAgent
    from src.database import DatabaseBuilder, get_db

    conn = get_db()
    try:
        db = DatabaseBuilder(conn)
        agent = MTGVoiceAgent(db=db)
        LOGGER.info("Starting local MTG Tkinter application")
        launch_gui(LocalAgentBackend(agent))
    finally:
        conn.close()


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        LOGGER.exception("Application failed")
        _notify_failure(str(exc))
        raise SystemExit(1) from exc
