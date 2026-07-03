#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import queue
import re
import sys
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .audio import wav_bytes_from_float32_mono
from .database import DatabaseBuilder, get_db
from .pipelines import MTGPipelineManager, get_pipeline_manager

LOGGER = logging.getLogger("mtg.agent")
REACT_MAX_STEPS = int(os.getenv("REACT_MAX_STEPS", "4"))
PROMPTS_DIR = Path(os.getenv("PROMPTS_DIR", "prompts"))

DEFAULT_INTENT_SYSTEM_PROMPT = """You are a Magic: The Gathering rules judge parser.
You receive player's questions about cards, mechanics, and rules. You can also receive questions about recommendations for decks.
You must extract the intent of the player's question and return it in a valid JSON format.
Return ONLY valid JSON with this exact shape:
{
  "cards_mentioned": ["..."],
  "mechanics_involved": ["..."],
  "core_interaction": "..."
}
"""

DEFAULT_REACT_SYSTEM_PROMPT = """You are an MTG judge agent with access to a card_embeddings vector database.

Each turn, return ONLY JSON using one of these actions:
1) Search the database:
{"thought":"...", "action":"SEARCH", "candidates":["card name", "mechanic", "rules phrase"]}
2) Provide the final ruling:
{"thought":"...", "action":"FINAL", "answer":"..."}
"""

DEFAULT_FALLBACK_JUDGE_PROMPT = "You are an MTG Level 3 judge. Answer using only provided context."


def wav_bytes_from_float32_mono(audio: Any, sample_rate: int) -> bytes:
    pcm16 = array.array("h")
    for sample in _float_samples(audio):
        if sample > 1.0:
            sample = 1.0
        elif sample < -1.0:
            sample = -1.0
        pcm16.append(int(sample * 32767.0))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def load_prompt(filename: str, default: str) -> str:
    path = PROMPTS_DIR / filename
    if path.is_file():
        LOGGER.info("Loaded prompt from %s", path)
        return path.read_text(encoding="utf-8").strip()
    LOGGER.info("Using built-in prompt for %s", filename)
    return default.strip()


def configure_logging() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


@dataclass
class Intent:
    cards_mentioned: list[str]
    mechanics_involved: list[str]
    core_interaction: str


@dataclass
class ReActTrace:
    steps: list[dict[str, Any]] = field(default_factory=list)


def wav_bytes_to_float32_mono(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width}")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio.astype(np.float32), sample_rate


def resample_to_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == 16000:
        return audio
    from scipy.signal import resample_poly

    return resample_poly(audio, 16000, sample_rate).astype(np.float32)


class MTGVoiceAgent:
    def __init__(
        self,
        db: DatabaseBuilder,
        pipelines: MTGPipelineManager | None = None,
    ) -> None:
        self.db = db
        self.pipelines = pipelines or get_pipeline_manager()

    @staticmethod
    def _wav_bytes_from_float32_mono(audio: np.ndarray, sample_rate: int) -> bytes:
        clipped = np.clip(audio, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()

    def record_until_pause_or_timeout(
        self,
        sample_rate: int = 16000,
        pause_ms: int = 400,
        max_seconds: int = 30,
        block_ms: int = 30,
    ) -> np.ndarray:
        try:
            import sounddevice as sd
        except Exception as exc:
            raise RuntimeError("Microphone capture requires PortAudio/sounddevice.") from exc

        silence_blocks_needed = max(1, int(pause_ms / block_ms))
        max_blocks = int((max_seconds * 1000) / block_ms)
        q: queue.Queue[np.ndarray] = queue.Queue()

        def callback(indata: np.ndarray, frames: int, t: Any, status: Any) -> None:
            if status:
                print(f"[audio] status: {status}", file=sys.stderr)
            q.put(indata.copy())

        blocksize = int(sample_rate * (block_ms / 1000.0))
        chunks: list[np.ndarray] = []
        silent_streak = 0
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            callback=callback,
        ):
            for _ in range(max_blocks):
                chunk = q.get()
                chunks.append(chunk)
                rms = float(np.sqrt(np.mean(np.square(chunk))))
                if rms < 0.008:
                    silent_streak += 1
                    if silent_streak >= silence_blocks_needed and len(chunks) > 4:
                        break
                else:
                    silent_streak = 0

        audio = np.concatenate(chunks, axis=0).reshape(-1)
        if audio.size == 0:
            raise RuntimeError("No audio captured")
        return audio.astype(np.float32)

    @staticmethod
    def _parse_json_block(text: str) -> dict[str, Any]:
        stripped = text.strip()
        if not stripped:
            raise json.JSONDecodeError("Empty model response", stripped, 0)
        candidates = [stripped]
        first = stripped.find("{")
        last = stripped.rfind("}")
        if first >= 0 and last > first:
            candidates.append(stripped[first : last + 1])
        for candidate in candidates:
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
        relaxed = MTGVoiceAgent._parse_json_relaxed(stripped)
        if relaxed is not None:
            return relaxed
        raise json.JSONDecodeError("Could not parse model JSON", stripped, 0)

    @staticmethod
    def _parse_json_relaxed(text: str) -> dict[str, Any] | None:
        action_match = re.search(r'"action"\s*:\s*"(SEARCH|FINAL)"', text, re.IGNORECASE)
        if not action_match:
            return None
        action = action_match.group(1).upper()
        result: dict[str, Any] = {"action": action}
        thought_match = re.search(r'"thought"\s*:\s*"(.*?)(?:"|$)', text, re.DOTALL)
        if thought_match:
            result["thought"] = thought_match.group(1)
        if action == "FINAL":
            answer_match = re.search(r'"answer"\s*:\s*"(.*)', text, re.DOTALL)
            if answer_match:
                answer = answer_match.group(1).rstrip().rstrip('"}').rstrip()
                result["answer"] = answer
        else:
            candidates: list[str] = []
            for match in re.finditer(r'"([^"]{2,})"', text):
                value = match.group(1)
                if value.upper() in {"SEARCH", "FINAL", "thought", "action", "candidates"}:
                    continue
                if value not in candidates:
                    candidates.append(value)
            if candidates:
                result["candidates"] = candidates[:6]
        return result

    def _recover_react_action(self, raw: str, intent: Intent) -> dict[str, Any]:
        relaxed = self._parse_json_relaxed(raw)
        if relaxed and str(relaxed.get("action", "")).upper() == "FINAL":
            answer = str(relaxed.get("answer", "")).strip()
            if answer:
                return relaxed
        return {
            "thought": "Recovered from invalid model JSON",
            "action": "SEARCH",
            "candidates": intent.cards_mentioned + intent.mechanics_involved + [intent.core_interaction],
        }

    def _fallback_intent(self, question: str) -> Intent:
        return Intent(
            cards_mentioned=[],
            mechanics_involved=[],
            core_interaction=question.strip(),
        )

    def extract_intent_from_text(
        self,
        question: str,
        on_token: Callable[[str], None] | None = None,
    ) -> Intent:
        LOGGER.info("Step 2: intent extraction")
        try:
            content = self.pipelines.generate_text(
                load_prompt("intent_system.txt", DEFAULT_INTENT_SYSTEM_PROMPT),
                f"Question:\n{question}",
                temperature=0.1,
                max_new_tokens=256,
                on_token=on_token,
            )
            data = self._parse_json_block(content)
        except (json.JSONDecodeError, RuntimeError) as exc:
            LOGGER.warning("Intent extraction failed, using fallback: %s", exc)
            return self._fallback_intent(question)
        return Intent(
            cards_mentioned=[str(x) for x in data.get("cards_mentioned", [])],
            mechanics_involved=[str(x) for x in data.get("mechanics_involved", [])],
            core_interaction=str(data.get("core_interaction", "")).strip() or question,
        )

    def transcribe_audio(
        self,
        wav_bytes: bytes,
        on_partial: Callable[[str], None] | None = None,
    ) -> str:
        LOGGER.info("Step 1: Ollama ASR")
        audio, sample_rate = wav_bytes_to_float32_mono(wav_bytes)
        audio = resample_to_16k(audio, sample_rate)
        return self.pipelines.transcribe(audio, 16000, on_partial=on_partial)

    @staticmethod
    def _format_chunks(chunks: list[dict[str, Any]]) -> str:
        if not chunks:
            return "No chunks retrieved yet."
        return "\n---\n".join(
            [
                f"Card: {c['name']} ({c['type_line']})\nOracle: {c['oracle_text']}\nRulings:\n{c['rulings']}"
                for c in chunks
            ]
        )

    def react_rag_loop(
        self,
        question: str,
        intent: Intent,
        on_token: Callable[[str], None] | None = None,
    ) -> tuple[str, list[dict[str, Any]], ReActTrace]:
        LOGGER.info("Step 3: ReAct RAG loop")
        trace = ReActTrace()
        collected: dict[str, dict[str, Any]] = {}
        observations: list[dict[str, Any]] = []

        for step in range(1, REACT_MAX_STEPS + 1):
            user_prompt = (
                f"[Question]\n{question}\n\n"
                f"[Intent JSON]\n{json.dumps(intent.__dict__, ensure_ascii=True)}\n\n"
                f"[Observations]\n{json.dumps(observations, ensure_ascii=True)}\n\n"
                f"[Retrieved Context]\n{self._format_chunks(list(collected.values()))}\n"
            )
            raw = self.pipelines.generate_text(
                load_prompt("react_system.txt", DEFAULT_REACT_SYSTEM_PROMPT),
                user_prompt,
                temperature=0.1,
                max_new_tokens=768,
            )
            try:
                action = self._parse_json_block(raw)
            except json.JSONDecodeError as exc:
                LOGGER.warning("ReAct JSON parse failed at step %s: %s", step, exc)
                action = self._recover_react_action(raw, intent)
            trace.steps.append({"step": step, "raw": raw, "parsed": action})
            LOGGER.info("ReAct step %s action=%s", step, action.get("action"))

            if str(action.get("action", "")).upper() == "FINAL":
                answer = str(action.get("answer", "")).strip()
                if answer:
                    return answer, list(collected.values()), trace

            candidates = action.get("candidates") or []
            if not candidates:
                candidates = intent.cards_mentioned + intent.mechanics_involved + [intent.core_interaction]
            hits = self.db.query_embeddings_by_terms(
                [str(c) for c in candidates],
                embed_fn=self.pipelines.embed,
                limit_per_term=4,
            )
            for hit in hits:
                collected[hit["oracle_id"]] = hit
            observations.append(
                {
                    "step": step,
                    "candidates": candidates,
                    "hits": [{"name": h["name"], "oracle_id": h["oracle_id"]} for h in hits],
                }
            )

        LOGGER.info("Step 4: final answer after ReAct max steps")
        fallback_prompt = (
            f"[Question]\n{question}\n\n"
            f"[Intent JSON]\n{json.dumps(intent.__dict__, ensure_ascii=True)}\n\n"
            f"[Context]\n{self._format_chunks(list(collected.values()))}\n"
        )
        answer = self.pipelines.generate_text(
            load_prompt("fallback_judge.txt", DEFAULT_FALLBACK_JUDGE_PROMPT),
            fallback_prompt,
            temperature=0.2,
            max_new_tokens=512,
            on_token=on_token,
        )
        return answer, list(collected.values()), trace

    def process_question(
        self,
        question: str,
        on_status: Callable[[str], None] | None = None,
        on_answer_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        if on_status:
            on_status("Extracting intent...")
        intent = self.extract_intent_from_text(question)
        if on_status:
            on_status("Running ReAct RAG...")
        answer, chunks, trace = self.react_rag_loop(question, intent, on_token=on_answer_token)
        return {
            "transcription": question,
            "intent": intent.__dict__,
            "chunks": chunks,
            "react_trace": trace.steps,
            "answer": answer,
        }

    def process_audio_bytes(
        self,
        wav_bytes: bytes,
        on_status: Callable[[str], None] | None = None,
        on_transcript_partial: Callable[[str], None] | None = None,
        on_answer_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        if on_status:
            on_status("Transcribing audio...")
        transcription = self.transcribe_audio(wav_bytes, on_partial=on_transcript_partial)
        result = self.process_question(
            transcription,
            on_status=on_status,
            on_answer_token=on_answer_token,
        )
        result["transcription"] = transcription
        return result


def cli() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="MTG voice agent (Ollama ASR + cloud LLM)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    build = sub.add_parser("build", help="Initialize DB and ingest+embed")
    build.add_argument("--oracle-cards", required=True)
    build.add_argument("--unique-artwork", required=True)
    build.add_argument("--rulings", required=True)
    build.add_argument("--embedding-limit", type=int, default=None)

    sub.add_parser("run", help="CLI audio loop")

    args = parser.parse_args()
    conn = get_db()
    try:
        db = DatabaseBuilder(conn)
        if args.cmd == "build":
            db.build_all(
                oracle_cards_path=args.oracle_cards,
                unique_artwork_path=args.unique_artwork,
                rulings_path=args.rulings,
                embedding_limit=args.embedding_limit,
            )
            return

        agent = MTGVoiceAgent(db=db)
        print("MTG audio loop started (Ctrl+C to quit)")
        while True:
            try:
                t0 = time.time()
                audio = agent.record_until_pause_or_timeout()
                wav_bytes = agent._wav_bytes_from_float32_mono(audio, 16000)
                result = agent.process_audio_bytes(wav_bytes)
                elapsed = time.time() - t0
                print(f"[transcription] {result['transcription']}")
                print(f"[answer] ({elapsed:.2f}s)\n{result['answer']}\n")
            except KeyboardInterrupt:
                print("\nStopped.")
                break
            except Exception as exc:
                print(f"[error] {exc}", file=sys.stderr)
    finally:
        conn.close()


if __name__ == "__main__":
    cli()
