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

from .agent_log import AgentSessionLogger
from .audio import wav_bytes_from_float32_mono
from .database import DatabaseBuilder, get_db
from .pipelines import MTGPipelineManager, get_pipeline_manager
from .text_extract import parse_intent_response, parse_react_action_relaxed

LOGGER = logging.getLogger("mtg.agent")
REACT_MAX_STEPS = int(os.getenv("REACT_MAX_STEPS", "4"))
PROMPTS_DIR = Path(os.getenv("PROMPTS_DIR", "prompts"))

DEFAULT_INTENT_SYSTEM_PROMPT = """You extract database search terms from Magic: The Gathering rules questions.

Reply with EXACTLY two lines and nothing else. No explanation, no JSON, no preamble, no reasoning.

Line 1 — card names separated by | (a single - if none)
Line 2 — rules keywords or mechanics separated by | (a single - if none)

Examples:
Deflecting Swat
cost|redirect|instant

Lightning Bolt|Shock
damage|stack

-
lands|mana curve|deck building
"""

DEFAULT_REACT_SYSTEM_PROMPT = """You are an MTG judge agent with access to a card_embeddings vector database.

Each turn, return ONLY JSON using one of these actions:
1) Search the database:
{"thought":"...", "action":"SEARCH", "candidates":["card name", "mechanic", "rules phrase"]}
2) Provide the final ruling:
{"thought":"...", "action":"FINAL", "answer":"..."}
"""

DEFAULT_FALLBACK_JUDGE_PROMPT = "You are an MTG Level 3 judge. Answer using only provided context."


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
    card_names: list[str]
    keywords: list[str]

    @property
    def search_terms(self) -> list[str]:
        return [*self.card_names, *self.keywords]

    def format_for_prompt(self) -> str:
        cards = "|".join(self.card_names) if self.card_names else "-"
        keywords = "|".join(self.keywords) if self.keywords else "-"
        return f"cards: {cards}\nkeywords: {keywords}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_names": self.card_names,
            "keywords": self.keywords,
            "search_terms": self.search_terms,
        }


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
        return parse_react_action_relaxed(text)

    @classmethod
    def _parse_intent_response(cls, text: str, question: str) -> Intent:
        card_names, keywords = parse_intent_response(text, question)
        return Intent(card_names=card_names, keywords=keywords)

    def _recover_react_action(self, raw: str, intent: Intent) -> dict[str, Any]:
        relaxed = self._parse_json_relaxed(raw)
        if relaxed and str(relaxed.get("action", "")).upper() == "FINAL":
            answer = str(relaxed.get("answer", "")).strip()
            if answer:
                return relaxed
        return {
            "thought": "Recovered from invalid model JSON",
            "action": "SEARCH",
            "candidates": intent.search_terms,
        }

    def _fallback_intent(self, question: str) -> Intent:
        card_names, keywords = parse_intent_response("", question)
        return Intent(card_names=card_names, keywords=keywords)

    def _retrieve_chunks_for_terms(self, terms: list[str]) -> list[dict[str, Any]]:
        cleaned = [str(term).strip() for term in terms if str(term).strip()]
        if not cleaned:
            return []
        return self.db.query_embeddings_by_terms(
            cleaned,
            embed_fn=self.pipelines.embed,
            limit_per_term=4,
        )

    def _call_llm(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_new_tokens: int,
        on_token: Callable[[str], None] | None = None,
        model: str | None = None,
        json_mode: bool = False,
        session_log: AgentSessionLogger | None = None,
    ) -> str:
        model_name = (model or self.pipelines.ollama_model).strip()
        started = time.perf_counter()
        try:
            text = self.pipelines.generate_text(
                system_prompt,
                user_prompt,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                on_token=on_token,
                model=model_name,
                json_mode=json_mode,
            )
            if session_log:
                session_log.log_llm_interaction(
                    stage,
                    model=model_name,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    json_mode=json_mode,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_text=text,
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )
            return text
        except RuntimeError as exc:
            if session_log:
                session_log.log_llm_interaction(
                    stage,
                    model=model_name,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    json_mode=json_mode,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    error=str(exc),
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )
            raise

    def extract_intent_from_text(
        self,
        question: str,
        on_token: Callable[[str], None] | None = None,
        session_log: AgentSessionLogger | None = None,
    ) -> Intent:
        LOGGER.info("Step 2: intent extraction")
        system_prompt = load_prompt("intent_system.txt", DEFAULT_INTENT_SYSTEM_PROMPT)
        user_prompt = f"Question:\n{question}"
        raw_response = ""
        if session_log:
            session_log.log_stage("intent_extraction_start", {"question": question})
        try:
            raw_response = (
                self._call_llm(
                    stage="intent_extraction",
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=0.0,
                    max_new_tokens=48,
                    on_token=on_token,
                    model=self.pipelines.ollama_intent_model,
                    session_log=session_log,
                )
                or ""
            ).strip()
        except RuntimeError as exc:
            LOGGER.warning("Intent LLM call failed, using heuristics: %s", exc)
            raw_response = f"<error: {exc}>"

        if raw_response and not raw_response.startswith("<error:"):
            intent = self._parse_intent_response(raw_response, question)
        else:
            intent = self._fallback_intent(question)
        if session_log:
            session_log.log_stage("intent_extraction_result", intent.to_dict())
            session_log.log_intent(system_prompt, user_prompt, raw_response, intent.to_dict())
        return intent

    def transcribe_audio(
        self,
        wav_bytes: bytes,
        on_partial: Callable[[str], None] | None = None,
        session_log: AgentSessionLogger | None = None,
    ) -> str:
        LOGGER.info("Step 1: Ollama ASR")
        audio, sample_rate = wav_bytes_to_float32_mono(wav_bytes)
        audio = resample_to_16k(audio, sample_rate)
        if session_log:
            session_log.log_stage(
                "transcription_start",
                {
                    "input_wav_bytes": len(wav_bytes),
                    "input_samples": int(audio.shape[0]),
                    "sample_rate": 16000,
                    "asr_model": self.pipelines.ollama_asr_model,
                },
            )
        started = time.perf_counter()
        text = self.pipelines.transcribe(audio, 16000, on_partial=on_partial)
        if session_log:
            session_log.log_stage(
                "transcription_result",
                {
                    "duration_ms": int((time.perf_counter() - started) * 1000),
                    "chars": len(text),
                    "preview": text[:200],
                },
            )
        return text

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
        session_log: AgentSessionLogger | None = None,
    ) -> tuple[str, list[dict[str, Any]], ReActTrace]:
        LOGGER.info("Step 3: ReAct RAG loop")
        trace = ReActTrace()
        collected: dict[str, dict[str, Any]] = {}
        observations: list[dict[str, Any]] = []
        react_system = load_prompt("react_system.txt", DEFAULT_REACT_SYSTEM_PROMPT)
        if session_log:
            session_log.log_stage("react_loop_start", {"max_steps": REACT_MAX_STEPS})

        intent_hits = self._retrieve_chunks_for_terms(intent.search_terms)
        for hit in intent_hits:
            collected[hit["oracle_id"]] = hit
        if session_log and intent.search_terms:
            session_log.log_intent_retrieval(
                intent.search_terms,
                intent_hits,
                total_chunks=len(collected),
            )

        for step in range(1, REACT_MAX_STEPS + 1):
            user_prompt = (
                f"[Question]\n{question}\n\n"
                f"[Intent]\n{intent.format_for_prompt()}\n\n"
                f"[Observations]\n{json.dumps(observations, ensure_ascii=True)}\n\n"
                f"[Retrieved Context]\n{self._format_chunks(list(collected.values()))}\n"
            )
            raw = ""
            try:
                raw = self._call_llm(
                    stage=f"react_step_{step}",
                    system_prompt=react_system,
                    user_prompt=user_prompt,
                    temperature=0.0,
                    max_new_tokens=512,
                    json_mode=True,
                    session_log=session_log,
                )
            except RuntimeError as exc:
                LOGGER.warning("ReAct LLM call failed at step %s: %s", step, exc)
                raw = ""

            if not raw.strip():
                if collected and step == 1:
                    action = {"action": "SEARCH", "candidates": intent.search_terms}
                elif collected:
                    action = {
                        "action": "FINAL",
                        "answer": self._format_chunks(list(collected.values())),
                    }
                else:
                    action = self._recover_react_action("", intent)
            else:
                try:
                    action = self._parse_json_block(raw)
                except json.JSONDecodeError as exc:
                    LOGGER.warning("ReAct JSON parse failed at step %s: %s", step, exc)
                    action = self._recover_react_action(raw, intent)
            trace.steps.append({"step": step, "raw": raw, "parsed": action})
            LOGGER.info("ReAct step %s action=%s", step, action.get("action"))

            if str(action.get("action", "")).upper() == "FINAL":
                answer = str(action.get("answer", "")).strip()
                if session_log:
                    session_log.log_react_step(
                        step,
                        react_system,
                        user_prompt,
                        raw,
                        action,
                        total_chunks=len(collected),
                    )
                if answer:
                    return answer, list(collected.values()), trace

            candidates = action.get("candidates") or []
            if not candidates:
                candidates = intent.search_terms
            before = set(collected)
            hits = self.db.query_embeddings_by_terms(
                [str(c) for c in candidates],
                embed_fn=self.pipelines.embed,
                limit_per_term=4,
            )
            for hit in hits:
                collected[hit["oracle_id"]] = hit
            new_hits = [hit for hit in hits if hit["oracle_id"] not in before]
            observations.append(
                {
                    "step": step,
                    "candidates": candidates,
                    "hits": [{"name": h["name"], "oracle_id": h["oracle_id"]} for h in hits],
                }
            )
            if session_log:
                session_log.log_react_step(
                    step,
                    react_system,
                    user_prompt,
                    raw,
                    action,
                    search_candidates=[str(c) for c in candidates],
                    new_hits=new_hits,
                    total_chunks=len(collected),
                )

        LOGGER.info("Step 4: final answer after ReAct max steps")
        fallback_system = load_prompt("fallback_judge.txt", DEFAULT_FALLBACK_JUDGE_PROMPT)
        fallback_prompt = (
            f"[Question]\n{question}\n\n"
            f"[Intent]\n{intent.format_for_prompt()}\n\n"
            f"[Context]\n{self._format_chunks(list(collected.values()))}\n"
        )
        answer = ""
        try:
            answer = self._call_llm(
                stage="fallback_answer",
                system_prompt=fallback_system,
                user_prompt=fallback_prompt,
                temperature=0.0,
                max_new_tokens=384,
                on_token=on_token,
                json_mode=False,
                session_log=session_log,
            )
        except RuntimeError as exc:
            LOGGER.warning("Fallback LLM call failed: %s", exc)
        if not answer.strip() and collected:
            answer = (
                "I found relevant card context but could not generate a full ruling.\n\n"
                + self._format_chunks(list(collected.values()))
            )
        if session_log:
            session_log.log_fallback(
                fallback_system,
                fallback_prompt,
                answer,
                total_chunks=len(collected),
            )
        return answer, list(collected.values()), trace

    def process_question(
        self,
        question: str,
        on_status: Callable[[str], None] | None = None,
        on_answer_token: Callable[[str], None] | None = None,
        session_log: AgentSessionLogger | None = None,
    ) -> dict[str, Any]:
        owns_log = session_log is None
        session_log = session_log or AgentSessionLogger()
        if owns_log:
            session_log.begin("question")
        try:
            if on_status:
                on_status("Extracting intent...")
            if session_log:
                session_log.log_stage("question_start", {"question": question})
            intent = self.extract_intent_from_text(question, session_log=session_log)
            if on_status:
                on_status("Running ReAct RAG...")
            answer, chunks, trace = self.react_rag_loop(
                question,
                intent,
                on_token=on_answer_token,
                session_log=session_log,
            )
            result = {
                "transcription": question,
                "intent": intent.to_dict(),
                "chunks": chunks,
                "react_trace": trace.steps,
                "answer": answer,
            }
            session_log.log_result(result)
            return result
        except Exception as exc:
            if session_log:
                session_log.log_stage("question_error", {"error": str(exc)})
            raise
        finally:
            if owns_log:
                session_log.flush()

    def process_audio_bytes(
        self,
        wav_bytes: bytes,
        on_status: Callable[[str], None] | None = None,
        on_transcript_partial: Callable[[str], None] | None = None,
        on_answer_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        session_log = AgentSessionLogger()
        session_log.begin("audio")
        try:
            if on_status:
                on_status("Transcribing audio...")
            transcription = self.transcribe_audio(
                wav_bytes,
                on_partial=on_transcript_partial,
                session_log=session_log,
            )
            session_log.log_transcription(transcription, audio_bytes=len(wav_bytes))
            result = self.process_question(
                transcription,
                on_status=on_status,
                on_answer_token=on_answer_token,
                session_log=session_log,
            )
            result["transcription"] = transcription
            return result
        except Exception as exc:
            session_log.log_stage("audio_error", {"error": str(exc)})
            raise
        finally:
            session_log.flush()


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
