#!/usr/bin/env python3
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import tkinter as tk
import urllib.error
import urllib.request
from collections.abc import Callable
from tkinter import scrolledtext
from typing import Any, Protocol

from .audio import wav_bytes_from_float32_mono

LOGGER = logging.getLogger("mtg.gui")

RECORD_IDLE_BG = "#1a6b4a"
RECORD_ACTIVE_BG = "#c0392b"
RECORD_DISABLED_BG = "#4a4a4a"
RECORD_FG = "#ffffff"


def running_under_rosetta() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import subprocess

        value = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "sysctl.proc_translated"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return value == "1"
    except Exception:
        return False


def ensure_native_arm64() -> None:
    """Re-launch this process under arm64 when started via Rosetta."""
    if sys.platform != "darwin" or os.environ.get("MTG_NATIVE_ARM64") == "1":
        return
    if not running_under_rosetta():
        return
    os.environ["MTG_NATIVE_ARM64"] = "1"
    os.execvp("/usr/bin/arch", ["arch", "-arm64", sys.executable, *sys.argv])


class AgentBackend(Protocol):
    def wav_bytes_from_float32_mono(self, audio: Any, sample_rate: int) -> bytes: ...

    def process_question(
        self,
        question: str,
        on_status: Callable[[str], None] | None = None,
        on_answer_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]: ...

    def process_audio_bytes(
        self,
        wav_bytes: bytes,
        on_status: Callable[[str], None] | None = None,
        on_transcript_partial: Callable[[str], None] | None = None,
        on_answer_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]: ...


class LocalAgentBackend:
    def __init__(self, agent: Any) -> None:
        self._agent = agent

    @staticmethod
    def wav_bytes_from_float32_mono(audio: Any, sample_rate: int) -> bytes:
        return wav_bytes_from_float32_mono(audio, sample_rate)

    def process_question(
        self,
        question: str,
        on_status: Callable[[str], None] | None = None,
        on_answer_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        return self._agent.process_question(
            question,
            on_status=on_status,
            on_answer_token=on_answer_token,
        )

    def process_audio_bytes(
        self,
        wav_bytes: bytes,
        on_status: Callable[[str], None] | None = None,
        on_transcript_partial: Callable[[str], None] | None = None,
        on_answer_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        return self._agent.process_audio_bytes(
            wav_bytes,
            on_status=on_status,
            on_transcript_partial=on_transcript_partial,
            on_answer_token=on_answer_token,
        )


class RemoteAgentBackend:
    def __init__(self, base_url: str, timeout: float = 600.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @staticmethod
    def wav_bytes_from_float32_mono(audio: Any, sample_rate: int) -> bytes:
        return wav_bytes_from_float32_mono(audio, sample_rate)

    def health(self) -> dict[str, Any]:
        return self._get_json("/health")

    @staticmethod
    def _dispatch_event(
        event: dict[str, Any],
        on_status: Callable[[str], None] | None,
        on_transcript_partial: Callable[[str], None] | None,
        on_answer_token: Callable[[str], None] | None,
    ) -> dict[str, Any] | None:
        kind = event.get("type")
        if kind == "status" and on_status:
            on_status(str(event.get("text", "")))
        elif kind == "transcript" and on_transcript_partial:
            on_transcript_partial(str(event.get("text", "")))
        elif kind == "token" and on_answer_token:
            on_answer_token(str(event.get("text", "")))
        elif kind == "done":
            return event.get("result") or {}
        elif kind == "error":
            raise RuntimeError(str(event.get("message", "API error")))
        return None

    def _stream_events(
        self,
        path: str,
        body: bytes | None,
        content_type: str | None,
        on_status: Callable[[str], None] | None,
        on_transcript_partial: Callable[[str], None] | None,
        on_answer_token: Callable[[str], None] | None,
    ) -> dict[str, Any]:
        headers = {"Accept": "text/event-stream"}
        if content_type:
            headers["Content-Type"] = content_type
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip())
                result = self._dispatch_event(
                    event,
                    on_status,
                    on_transcript_partial,
                    on_answer_token,
                )
                if result is not None:
                    return result
        raise RuntimeError("API stream ended without a result")

    def _get_json(self, path: str) -> dict[str, Any]:
        request = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    def process_question(
        self,
        question: str,
        on_status: Callable[[str], None] | None = None,
        on_answer_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        payload = json.dumps({"question": question}).encode("utf-8")
        if on_status or on_answer_token:
            return self._stream_events(
                "/api/question/stream",
                payload,
                "application/json",
                on_status,
                None,
                on_answer_token,
            )
        request = urllib.request.Request(
            f"{self.base_url}/api/question",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def process_audio_bytes(
        self,
        wav_bytes: bytes,
        on_status: Callable[[str], None] | None = None,
        on_transcript_partial: Callable[[str], None] | None = None,
        on_answer_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        if on_status or on_transcript_partial or on_answer_token:
            return self._stream_events(
                "/api/audio/stream",
                wav_bytes,
                "audio/wav",
                on_status,
                on_transcript_partial,
                on_answer_token,
            )
        request = urllib.request.Request(
            f"{self.base_url}/api/audio",
            data=wav_bytes,
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))


class MTGGui:
    def __init__(self, backend: AgentBackend) -> None:
        self.backend = backend
        self.root = tk.Tk()
        self.root.title("Niv-Quizzet")
        self.root.geometry("360x270")
        self.root.minsize(320, 240)
        self.root.configure(bg="#111111")

        self._recording = False
        self._audio_frames: list = []
        self._stream = None
        self._busy = False
        self._space_held = False
        self._hold_active = False

        self._build_widgets()
        self._bind_shortcuts()

    def _build_widgets(self) -> None:
        outer = tk.Frame(self.root, bg="#111111", padx=16, pady=16)
        outer.pack(fill=tk.BOTH, expand=True)

        self.soundbar = tk.Canvas(
            outer,
            height=34,
            bg="#111111",
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.soundbar.pack(fill=tk.X, pady=(0, 8))
        self._soundbar_rect = self.soundbar.create_rectangle(
            2,
            4,
            2,
            30,
            fill=RECORD_IDLE_BG,
            outline="",
        )
        self._soundbar_text = self.soundbar.create_text(
            10,
            17,
            text="Hold to Ask",
            anchor="w",
            fill=RECORD_FG,
            font=("Helvetica", 10, "bold"),
        )
        self.soundbar.bind("<Configure>", self._on_soundbar_resize)

        hint = tk.Label(
            outer,
            text="Click/hold the sound bar, or hold Spacebar",
            font=("Helvetica", 10),
            bg="#111111",
            fg="#9a9a9a",
        )
        hint.pack(fill=tk.X, pady=(0, 8))

        self.status_var = tk.StringVar(value="Ready")
        status = tk.Label(
            outer,
            textvariable=self.status_var,
            font=("Helvetica", 10),
            bg="#111111",
            fg="#d0d0d0",
            anchor=tk.W,
        )
        status.pack(fill=tk.X, pady=(0, 6))

        self.response_box = scrolledtext.ScrolledText(
            outer,
            height=6,
            wrap=tk.WORD,
            font=("Helvetica", 10),
            bg="#1c1c1c",
            fg="#f2f2f2",
            insertbackground="#f2f2f2",
            relief=tk.FLAT,
            padx=10,
            pady=10,
            state=tk.DISABLED,
        )
        self.response_box.pack(fill=tk.BOTH, expand=False)

    def _bind_shortcuts(self) -> None:
        self.soundbar.bind("<ButtonPress-1>", self._on_hold_start)
        self.soundbar.bind("<ButtonRelease-1>", self._on_hold_end)
        self.soundbar.bind("<Leave>", self._on_pointer_leave)

        self.root.bind("<KeyPress-space>", self._on_space_press)
        self.root.bind("<KeyRelease-space>", self._on_space_release)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self) -> None:
        if self._recording:
            self._stop_record(submit=False)
        self.root.destroy()

    def _on_pointer_leave(self, _event) -> None:
        if self._hold_active and not self._space_held:
            self._on_hold_end(_event)

    def _on_hold_start(self, _event=None) -> None:
        if self._busy or self._recording:
            return
        self._hold_active = True
        self._start_record()

    def _on_hold_end(self, _event=None) -> None:
        if not self._hold_active and not self._recording:
            return
        self._hold_active = False
        if self._recording:
            self._stop_record(submit=True)

    def _on_space_press(self, event) -> None:
        if self._busy or self._recording or self._space_held:
            return
        if event.keysym != "space":
            return
        self._space_held = True
        self._hold_active = True
        self._start_record()

    def _on_space_release(self, _event) -> None:
        if not self._space_held:
            return
        self._space_held = False
        self._hold_active = False
        if self._recording:
            self._stop_record(submit=True)

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)
        self.root.update_idletasks()

    def _set_response_text(self, text: str) -> None:
        self.response_box.configure(state=tk.NORMAL)
        self.response_box.delete("1.0", tk.END)
        self.response_box.insert(tk.END, text)
        self.response_box.configure(state=tk.DISABLED)
        self.response_box.see(tk.END)

    def _set_record_visual(self, recording: bool, disabled: bool = False) -> None:
        if disabled:
            bg = RECORD_DISABLED_BG
            text = "Thinking..."
        elif recording:
            bg = RECORD_ACTIVE_BG
            text = "Listening..."
        else:
            bg = RECORD_IDLE_BG
            text = "Hold to Ask"
        self.soundbar.itemconfigure(self._soundbar_rect, fill=bg)
        self.soundbar.itemconfigure(self._soundbar_text, text=text)
        self.soundbar.configure(cursor="arrow" if disabled else "hand2")

    def _on_soundbar_resize(self, event) -> None:
        self.soundbar.coords(self._soundbar_rect, 2, 4, max(4, event.width - 2), 30)

    def _start_record(self) -> None:
        ensure_native_arm64()
        try:
            import sounddevice as sd
        except Exception as exc:
            self._set_status(f"Audio unavailable: {exc}")
            self._hold_active = False
            self._space_held = False
            return

        self._audio_frames = []
        self._recording = True
        self._set_record_visual(recording=True)
        self._set_status("Recording...")
        self._set_response_text("Question:\n\nAnswer:")

        def callback(indata, frames, time_info, status) -> None:
            if status:
                LOGGER.warning("Audio status: %s", status)
            self._audio_frames.append(indata.copy())

        self._stream = sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="float32",
            callback=callback,
        )
        self._stream.start()

    def _stop_record(self, submit: bool) -> None:
        self._recording = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        if not submit:
            self._set_record_visual(recording=False)
            self._set_status("Ready")
            return

        if not self._audio_frames:
            self._set_record_visual(recording=False)
            self._set_status("No audio captured")
            return

        audio = [sample for frame in self._audio_frames for sample in frame.reshape(-1)]
        wav = self.backend.wav_bytes_from_float32_mono(audio, 16000)
        self._run_audio(wav)

    def _run_audio(self, wav: bytes) -> None:
        self._run_async(
            lambda callbacks: self.backend.process_audio_bytes(
                wav,
                on_status=callbacks.get("on_status"),
                on_transcript_partial=callbacks.get("on_transcript_partial"),
                on_answer_token=callbacks.get("on_answer_token"),
            ),
            question_text="",
        )

    def _run_async(self, fn, question_text: str) -> None:
        self._busy = True
        self._set_record_visual(recording=False, disabled=True)
        self._set_status("Processing...")
        self._set_response_text(f"Question: {question_text}\n\nAnswer:")

        state = {
            "question": question_text,
            "answer": "",
        }

        def on_status(status: str) -> None:
            self.root.after(0, lambda: self._set_status(status))

        def on_transcript_partial(partial: str) -> None:
            state["question"] = partial
            self.root.after(0, lambda: self._update_qa(state))

        def on_answer_token(token: str) -> None:
            state["answer"] += token
            self.root.after(0, lambda: self._update_qa(state))

        callbacks = {
            "on_status": on_status,
            "on_transcript_partial": on_transcript_partial,
            "on_answer_token": on_answer_token,
        }

        def worker() -> None:
            try:
                result = fn(callbacks)
                state["question"] = result.get("transcription", state["question"])
                state["answer"] = result.get("answer", state["answer"])
                self.root.after(0, lambda: self._update_qa(state))
                self.root.after(0, lambda: self._set_status("Done"))
            except Exception as exc:
                LOGGER.exception("Processing failed")
                self.root.after(0, lambda: self._set_status(f"Error: {exc}"))
            finally:
                self.root.after(0, self._unlock)

        threading.Thread(target=worker, daemon=True).start()

    def _update_qa(self, state: dict[str, str]) -> None:
        question = state.get("question", "").strip()
        answer = state.get("answer", "").strip()
        self._set_response_text(f"Question: {question}\n\nAnswer: {answer}")

    def _unlock(self) -> None:
        self._busy = False
        self._hold_active = False
        self._space_held = False
        self._set_record_visual(recording=False, disabled=False)
        if self.status_var.get().startswith("Error"):
            return
        if self.status_var.get() != "Done":
            self._set_status("Ready")

    def run(self) -> None:
        LOGGER.info("Launching Tkinter GUI")
        self.root.mainloop()


def launch_gui(backend: AgentBackend) -> None:
    MTGGui(backend).run()
