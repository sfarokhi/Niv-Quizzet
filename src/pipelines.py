#!/usr/bin/env python3
from __future__ import annotations

import io
import logging
import os
import re
import wave
from collections.abc import Callable
from typing import Any

import numpy as np

LOGGER = logging.getLogger("mtg.pipelines")

DEFAULT_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b-cloud")
DEFAULT_OLLAMA_INTENT_MODEL = os.getenv("OLLAMA_INTENT_MODEL", DEFAULT_OLLAMA_MODEL)
OLLAMA_GENERATION_PROFILE = os.getenv("OLLAMA_GENERATION_PROFILE", "fast").strip().lower()
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
DEFAULT_OLLAMA_ASR_MODEL = os.getenv(
    "OLLAMA_ASR_MODEL",
    "hf.co/mradermacher/Qwen3-ASR-0.6B-GGUF:Q6_K",
)
DEFAULT_OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "all-minilm:l6-v2")
EMBEDDING_DIM = 384
MAX_EMBED_CHARS = int(os.getenv("MAX_EMBED_CHARS", "700"))
ASR_STREAM_HOP_SECONDS = float(os.getenv("ASR_STREAM_HOP_SECONDS", "0.5"))
ASR_PROMPT = os.getenv(
    "ASR_PROMPT",
    "Transcribe the spoken English question about Magic: The Gathering rules. "
    "Output only the transcribed words with no tags, labels, or language metadata.",
)

_manager: "MTGPipelineManager | None" = None


def get_pipeline_manager() -> "MTGPipelineManager":
    global _manager
    if _manager is None:
        _manager = MTGPipelineManager()
    return _manager


class MTGPipelineManager:
    """Ollama ASR + Ollama cloud LLM + Ollama embeddings."""

    def __init__(
        self,
        ollama_host: str | None = None,
        ollama_model: str | None = None,
        ollama_asr_model: str | None = None,
        ollama_embed_model: str | None = None,
    ) -> None:
        self.ollama_host = (ollama_host or os.getenv("OLLAMA_HOST", DEFAULT_OLLAMA_HOST)).strip()
        self.ollama_model = (ollama_model or os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)).strip()
        self.ollama_intent_model = (
            os.getenv("OLLAMA_INTENT_MODEL", DEFAULT_OLLAMA_INTENT_MODEL).strip() or self.ollama_model
        )
        self.ollama_asr_model = (
            ollama_asr_model or os.getenv("OLLAMA_ASR_MODEL", DEFAULT_OLLAMA_ASR_MODEL)
        ).strip()
        self.ollama_embed_model = (
            ollama_embed_model or os.getenv("OLLAMA_EMBED_MODEL", DEFAULT_OLLAMA_EMBED_MODEL)
        ).strip()
        self._ollama_client: Any | None = None

    @property
    def ollama_client(self) -> Any:
        if self._ollama_client is None:
            from ollama import Client

            api_key = os.getenv("OLLAMA_API_KEY", "").strip()
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
            LOGGER.info(
                "Connecting to Ollama host=%s asr=%s llm=%s embed=%s",
                self.ollama_host,
                self.ollama_asr_model,
                self.ollama_model,
                self.ollama_embed_model,
            )
            self._ollama_client = Client(host=self.ollama_host, headers=headers)
        return self._ollama_client

    @staticmethod
    def _audio_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
        clipped = np.clip(audio, -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()

    @staticmethod
    def _prepare_embed_text(text: str) -> str:
        clean = (text if text else " ").strip() or " "
        if len(clean) <= MAX_EMBED_CHARS:
            return clean
        return clean[: MAX_EMBED_CHARS - 3] + "..."

    @classmethod
    def _message_fields(cls, chunk: Any) -> tuple[str, str]:
        message = chunk.get("message") if isinstance(chunk, dict) else getattr(chunk, "message", None)
        if message is None:
            return "", ""
        if isinstance(message, dict):
            content = str(message.get("content") or "")
            thinking = str(message.get("thinking") or "")
            return content, thinking
        return (
            str(getattr(message, "content", None) or ""),
            str(getattr(message, "thinking", None) or ""),
        )

    @classmethod
    def _chunk_content(cls, chunk: Any) -> str:
        content, thinking = cls._message_fields(chunk)
        return content or thinking

    @classmethod
    def _extract_message_content(cls, response: Any) -> str:
        if isinstance(response, dict):
            content, thinking = cls._message_fields(response)
        else:
            content, thinking = cls._message_fields({"message": getattr(response, "message", None)})
        return (content or thinking).strip()

    @staticmethod
    def _clean_transcription(text: str) -> str:
        clean = text.strip()
        if "<asr_text>" in clean.lower():
            clean = re.split(r"<\s*asr_text\s*>", clean, flags=re.IGNORECASE)[-1]
        clean = re.sub(r"^language\s+\S+\s*", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"</?\s*asr_text\s*>", "", clean, flags=re.IGNORECASE)
        return clean.strip()

    def _finalize_transcription(self, text: str) -> str:
        clean = self._clean_transcription(text)
        if not clean:
            raise RuntimeError("Ollama ASR returned empty transcription")
        if len(clean) < 3:
            raise RuntimeError(
                "Could not understand the recording. Hold the button longer and ask your question clearly."
            )
        return clean

    def _asr_messages(self, wav_bytes: bytes) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": ASR_PROMPT,
                "images": [wav_bytes],
            }
        ]

    def _transcribe_once(
        self,
        audio: np.ndarray,
        sample_rate: int,
        on_partial: Callable[[str], None] | None = None,
    ) -> str:
        wav_bytes = self._audio_to_wav_bytes(audio, sample_rate)
        options = {"num_ctx": 8192, "temperature": 0}
        if on_partial is None:
            response = self.ollama_client.chat(
                model=self.ollama_asr_model,
                messages=self._asr_messages(wav_bytes),
                stream=False,
                think=False,
                options=options,
            )
            text = self._extract_message_content(response)
            return self._clean_transcription(text)

        stream = self.ollama_client.chat(
            model=self.ollama_asr_model,
            messages=self._asr_messages(wav_bytes),
            stream=True,
            think=False,
            options=options,
        )
        parts: list[str] = []
        for chunk in stream:
            token = self._chunk_content(chunk)
            if not token:
                continue
            parts.append(token)
            on_partial(self._clean_transcription("".join(parts)))
        return self._clean_transcription("".join(parts))

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        on_partial: Callable[[str], None] | None = None,
    ) -> str:
        LOGGER.info("Ollama ASR transcription (%s samples @ %s Hz)", audio.shape[0], sample_rate)
        if on_partial is None:
            text = self._transcribe_once(audio, sample_rate)
            text = self._finalize_transcription(text)
            LOGGER.info("Transcription: %s", text)
            return text

        hop = max(1, int(sample_rate * ASR_STREAM_HOP_SECONDS))
        min_chunk = max(hop, int(sample_rate * 0.75))

        if audio.shape[0] <= min_chunk:
            text = self._transcribe_once(audio, sample_rate, on_partial=on_partial)
            text = self._finalize_transcription(text)
            LOGGER.info("Transcription: %s", text)
            return text

        for end in range(min_chunk, audio.shape[0] + 1, hop):
            try:
                self._transcribe_once(audio[:end], sample_rate, on_partial=on_partial)
            except RuntimeError:
                continue

        final_text = self._transcribe_once(audio, sample_rate, on_partial=on_partial)
        final_text = self._finalize_transcription(final_text)
        LOGGER.info("Transcription: %s", final_text)
        return final_text

    def _generation_options(
        self,
        temperature: float,
        max_new_tokens: int,
        *,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": max(temperature, 1e-5),
            "num_predict": max_new_tokens,
        }
        if OLLAMA_GENERATION_PROFILE == "fast":
            options.update(
                {
                    "num_ctx": OLLAMA_NUM_CTX,
                    "top_k": 20,
                    "top_p": 0.9,
                }
            )
        if json_mode:
            options["format"] = "json"
        return options

    def generate_text(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_new_tokens: int = 512,
        on_token: Callable[[str], None] | None = None,
        *,
        model: str | None = None,
        json_mode: bool = False,
    ) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        model_name = (model or self.ollama_model).strip()
        options = self._generation_options(temperature, max_new_tokens, json_mode=json_mode)
        LOGGER.info(
            "Ollama generation model=%s profile=%s (system=%s chars, user=%s chars)",
            model_name,
            OLLAMA_GENERATION_PROFILE,
            len(system),
            len(user),
        )

        if on_token is None:
            response = self.ollama_client.chat(
                model=model_name,
                messages=messages,
                stream=False,
                think=False,
                options=options,
            )
            text = self._extract_message_content(response)
            LOGGER.info("Ollama generation complete (%s chars)", len(text))
            if not text:
                raise RuntimeError(
                    f"Ollama model {model_name} returned an empty response"
                )
            return text

        stream = self.ollama_client.chat(
            model=model_name,
            messages=messages,
            stream=True,
            think=False,
            options=options,
        )
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        for chunk in stream:
            content, thinking = self._message_fields(chunk)
            if content:
                content_parts.append(content)
                on_token(content)
            elif thinking:
                thinking_parts.append(thinking)
        text = "".join(content_parts).strip() or "".join(thinking_parts).strip()
        LOGGER.info("Ollama generation complete (%s chars)", len(text))
        if not text:
            raise RuntimeError(
                f"Ollama model {model_name} returned an empty response"
            )
        return text

    def embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        prepared = [self._prepare_embed_text(t) for t in texts]
        vectors: list[list[float]] = []
        for i in range(0, len(prepared), batch_size):
            chunk = prepared[i : i + batch_size]
            response = self.ollama_client.embed(model=self.ollama_embed_model, input=chunk)
            embeddings = response.get("embeddings") if isinstance(response, dict) else response.embeddings
            vectors.extend(embeddings)
        return vectors

    def embed(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]
