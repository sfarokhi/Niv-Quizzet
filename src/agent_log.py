#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_lock = threading.Lock()
_TEXT_PREVIEW = int(os.getenv("AGENT_LOG_TEXT_PREVIEW", "280"))


def agent_log_path() -> Path:
    configured = os.getenv("AGENT_LOG_FILE", "logs/agent.log").strip()
    path = Path(configured)
    if path.is_absolute():
        return path
    root = os.getenv("MTG_PROJECT_ROOT", "").strip()
    base = Path(root) if root else Path.cwd()
    return base / path


def _truncate(text: str, limit: int = _TEXT_PREVIEW) -> str:
    normalized = (text or "").replace("\r\n", "\n").strip()
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit]}... ({len(normalized)} chars total)"


def summarize_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        "oracle_id": chunk.get("oracle_id"),
        "name": chunk.get("name"),
        "type_line": chunk.get("type_line"),
        "distance": chunk.get("distance"),
        "oracle_text": _truncate(str(chunk.get("oracle_text", ""))),
        "rulings": _truncate(str(chunk.get("rulings", ""))),
    }


class AgentSessionLogger:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or agent_log_path()
        self._buffer: list[str] = []

    def begin(self, source: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._buffer = [
            f"\n{'=' * 80}\n",
            f"SESSION {ts} ({source})\n",
            f"{'=' * 80}\n",
        ]

    def _section(self, title: str) -> None:
        self._buffer.append(f"\n--- {title} ---\n")

    def _block(self, label: str, content: str) -> None:
        self._buffer.append(f"[{label}]\n{content.rstrip()}\n")

    def log_stage(self, stage: str, details: str | dict[str, Any] = "") -> None:
        self._section(f"STAGE: {stage}")
        if isinstance(details, dict):
            self._block("details", json.dumps(details, indent=2, ensure_ascii=False))
        else:
            text = str(details).strip() or "(no details)"
            self._block("details", text)

    def log_llm_interaction(
        self,
        stage: str,
        *,
        model: str,
        temperature: float,
        max_new_tokens: int,
        json_mode: bool = False,
        system_prompt: str = "",
        user_prompt: str = "",
        response_text: str = "",
        error: str = "",
        duration_ms: int | None = None,
    ) -> None:
        self._section(f"LLM: {stage}")
        meta = {
            "model": model,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "json_mode": json_mode,
        }
        if duration_ms is not None:
            meta["duration_ms"] = duration_ms
        if error:
            meta["error"] = error
        self._block("meta", json.dumps(meta, indent=2, ensure_ascii=False))
        if system_prompt:
            self._block("system_prompt", system_prompt)
        if user_prompt:
            self._block("user_prompt", user_prompt)
        if response_text or error:
            self._block("response", response_text if response_text else f"<error: {error}>")

    def log_transcription(self, text: str, audio_bytes: int | None = None) -> None:
        self._section("TRANSCRIPTION")
        detail = text.strip()
        if audio_bytes is not None:
            detail = f"audio_bytes={audio_bytes}\n{detail}"
        self._block("transcript", detail)

    def log_intent(
        self,
        system_prompt: str,
        user_prompt: str,
        raw_response: str,
        intent: dict[str, Any],
    ) -> None:
        self._section("INTENT EXTRACTION")
        self._block("system_prompt", system_prompt)
        self._block("user_prompt", user_prompt)
        self._block("model_response", raw_response)
        self._block("parsed_intent", json.dumps(intent, indent=2, ensure_ascii=False))

    def log_intent_retrieval(
        self,
        search_terms: list[str],
        hits: list[dict[str, Any]],
        total_chunks: int,
    ) -> None:
        self._section("INTENT RETRIEVAL")
        self._block("search_terms", " | ".join(search_terms))
        self._block(
            "retrieval",
            f"new_hits: {len(hits)} | total_chunks: {total_chunks}",
        )
        if hits:
            preview = [summarize_chunk(hit) for hit in hits]
            self._block("chunk_preview", json.dumps(preview, indent=2, ensure_ascii=False))

    def log_react_step(
        self,
        step: int,
        system_prompt: str,
        user_prompt: str,
        raw_response: str,
        parsed_action: dict[str, Any],
        search_candidates: list[str] | None = None,
        new_hits: list[dict[str, Any]] | None = None,
        total_chunks: int = 0,
    ) -> None:
        self._section(f"REACT STEP {step}")
        self._block("system_prompt", system_prompt)
        self._block("user_prompt", user_prompt)
        self._block("model_response", raw_response)

        thought = parsed_action.get("thought")
        action = parsed_action.get("action")
        lines = [f"action: {action}"]
        if thought:
            lines.append(f"thought: {thought}")
        if parsed_action.get("candidates"):
            lines.append(
                "candidates: "
                + json.dumps(parsed_action.get("candidates"), ensure_ascii=False)
            )
        if parsed_action.get("answer"):
            lines.append(f"answer_preview: {_truncate(str(parsed_action.get('answer')), 400)}")
        self._block("parsed_action", "\n".join(lines))

        if search_candidates is not None:
            self._block(
                "search",
                f"candidates: {json.dumps(search_candidates, ensure_ascii=False)}\n"
                f"new_hits: {len(new_hits or [])} | total_chunks: {total_chunks}",
            )
            if new_hits:
                preview = [summarize_chunk(hit) for hit in new_hits]
                self._block("chunk_preview", json.dumps(preview, indent=2, ensure_ascii=False))

    def log_fallback(
        self,
        system_prompt: str,
        user_prompt: str,
        raw_response: str,
        total_chunks: int,
    ) -> None:
        self._section("FALLBACK ANSWER (max ReAct steps)")
        self._block("system_prompt", system_prompt)
        self._block("user_prompt", user_prompt)
        self._block("model_response", raw_response)
        self._block("context", f"total_chunks: {total_chunks}")

    def log_result(self, result: dict[str, Any]) -> None:
        self._section("SESSION RESULT")
        summary = {
            "transcription": result.get("transcription", ""),
            "answer_preview": _truncate(str(result.get("answer", "")), 400),
            "answer_chars": len(str(result.get("answer", ""))),
            "react_steps": len(result.get("react_trace", [])),
            "chunks_retrieved": len(result.get("chunks", [])),
            "intent": result.get("intent"),
        }
        self._block("summary", json.dumps(summary, indent=2, ensure_ascii=False))
        self._block("final_answer", str(result.get("answer", "")).strip())

    def flush(self) -> None:
        if not self._buffer:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = "".join(self._buffer)
        with _lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(payload)
        self._buffer = []
