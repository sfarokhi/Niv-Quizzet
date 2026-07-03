#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import os
import queue
import threading
from typing import Any

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, request

from .agent import MTGVoiceAgent, configure_logging
from .database import DatabaseBuilder, get_db

LOGGER = logging.getLogger("mtg.api")

_agent: MTGVoiceAgent | None = None
_agent_lock = threading.Lock()


def get_agent() -> MTGVoiceAgent:
    global _agent
    with _agent_lock:
        if _agent is None:
            conn = get_db()
            db = DatabaseBuilder(conn)
            _agent = MTGVoiceAgent(db=db)
            LOGGER.info("MTG voice agent initialized for API")
        return _agent


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=True)}\n\n"


def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/health")
    def health() -> Any:
        try:
            conn = get_db()
            conn.close()
            db_ok = True
        except Exception as exc:
            LOGGER.warning("Health check DB failure: %s", exc)
            db_ok = False
        return jsonify(
            {
                "status": "ok" if db_ok else "degraded",
                "db": db_ok,
                "service": "niv-quizzet",
            }
        )

    @app.post("/api/question")
    def question() -> Any:
        payload = request.get_json(force=True, silent=True) or {}
        question_text = str(payload.get("question", "")).strip()
        if not question_text:
            return jsonify({"error": "question is required"}), 400
        result = get_agent().process_question(question_text)
        return jsonify(result)

    @app.post("/api/question/stream")
    def question_stream() -> Any:
        payload = request.get_json(force=True, silent=True) or {}
        question_text = str(payload.get("question", "")).strip()
        if not question_text:
            return jsonify({"error": "question is required"}), 400
        agent = get_agent()
        event_queue: queue.Queue[dict[str, Any]] = queue.Queue()

        def worker() -> None:
            try:
                result = agent.process_question(
                    question_text,
                    on_status=lambda text: event_queue.put({"type": "status", "text": text}),
                    on_answer_token=lambda token: event_queue.put({"type": "token", "text": token}),
                )
                event_queue.put({"type": "done", "result": result})
            except Exception as exc:
                LOGGER.exception("Question stream failed")
                event_queue.put({"type": "error", "message": str(exc)})

        threading.Thread(target=worker, daemon=True).start()

        def generate():
            while True:
                event = event_queue.get()
                yield _sse(event)
                if event.get("type") in {"done", "error"}:
                    break

        return Response(generate(), mimetype="text/event-stream")

    @app.post("/api/audio")
    def audio() -> Any:
        wav_bytes = request.get_data()
        if not wav_bytes:
            return jsonify({"error": "audio body is required"}), 400
        result = get_agent().process_audio_bytes(wav_bytes)
        return jsonify(result)

    @app.post("/api/audio/stream")
    def audio_stream() -> Any:
        wav_bytes = request.get_data()
        if not wav_bytes:
            return jsonify({"error": "audio body is required"}), 400
        agent = get_agent()
        event_queue: queue.Queue[dict[str, Any]] = queue.Queue()

        def worker() -> None:
            try:
                result = agent.process_audio_bytes(
                    wav_bytes,
                    on_status=lambda text: event_queue.put({"type": "status", "text": text}),
                    on_transcript_partial=lambda text: event_queue.put(
                        {"type": "transcript", "text": text}
                    ),
                    on_answer_token=lambda token: event_queue.put({"type": "token", "text": token}),
                )
                event_queue.put({"type": "done", "result": result})
            except Exception as exc:
                LOGGER.exception("Audio stream failed")
                event_queue.put({"type": "error", "message": str(exc)})

        threading.Thread(target=worker, daemon=True).start()

        def generate():
            while True:
                event = event_queue.get()
                yield _sse(event)
                if event.get("type") in {"done", "error"}:
                    break

        return Response(generate(), mimetype="text/event-stream")

    return app


def main() -> None:
    configure_logging()
    load_dotenv()
    app = create_app()
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8080"))
    LOGGER.info("Starting MTG API on %s:%s", host, port)
    app.run(host=host, port=port, threaded=True)


if __name__ == "__main__":
    main()
