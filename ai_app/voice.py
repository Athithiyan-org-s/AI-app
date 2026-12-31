"""Local Voice Intelligence: CPU faster-whisper multilingual STT (EN/TA) + local Windows SAPI TTS fallback."""
from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .config import AppConfig, CONFIG


class LocalVoiceEngine:
    """Lazy-loaded CPU int8 faster-whisper STT + Windows SAPI WAV TTS."""

    def __init__(self, config: AppConfig = CONFIG, model_size: str = "small"):
        self.config = config
        self.model_size = os.getenv("THINKFRAME_WHISPER_MODEL", model_size)
        self.download_root = self.config.hf_root / "voice"
        if not os.getenv("THINKFRAME_WHISPER_MODEL") and self._cached("tiny") and not self._cached(model_size):
            self.model_size = "tiny"
        self._model: Any = None
        self._lock = threading.Lock()

    def _snapshot(self, size: str) -> Path | None:
        if size not in {"tiny", "small"}:
            return None
        root = self.download_root / f"models--Systran--faster-whisper-{size}"
        ref = root / "refs" / "main"
        try:
            revision = ref.read_text(encoding="utf8").strip() if ref.is_file() else ""
            candidates = sorted((root / "snapshots").glob("*"), key=lambda p: (p.name == revision, p.name), reverse=True)
            required = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
            return next((p for p in candidates if all((p / f).is_file() and (p / f).stat().st_size for f in required)), None)
        except OSError:
            return None

    def _cached(self, size: str) -> bool:
        return self._snapshot(size) is not None

    def is_stt_available(self) -> bool:
        import importlib.util
        return (self._cached(self.model_size)
                and importlib.util.find_spec("faster_whisper") is not None)

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            if not self.is_stt_available():
                raise RuntimeError("Local speech recognition has not been configured.")
            from faster_whisper import WhisperModel
            snapshot = self._snapshot(self.model_size)
            if snapshot is None:
                raise RuntimeError("Local speech files are incomplete.")
            # Run on CPU int8 so Ministral keeps full 4 GB RTX 3050 VRAM without unloading
            self._model = WhisperModel(
                str(snapshot),
                device="cpu",
                compute_type="int8",
                cpu_threads=4,
                download_root=str(self.download_root),
                local_files_only=True,
            )
            return self._model

    def status(self) -> dict[str, Any]:
        return {
            "stt_available": self.is_stt_available(),
            "stt_engine": "faster-whisper",
            "stt_model": self.model_size,
            "stt_revision": snapshot.name if (snapshot := self._snapshot(self.model_size)) else None,
            "stt_device": "cpu (int8)",
            "tts_available": os.name == "nt",
            "languages": ["en", "ta", "auto"],
        }

    def transcribe_bytes(
        self,
        audio_bytes: bytes,
        filename: str = "recording.webm",
        language: str | None = None,
    ) -> dict[str, Any]:
        if not audio_bytes or len(audio_bytes) < 256:
            return {"ok": False, "error": "Empty or too-short audio recording.", "text": ""}
        if not self.is_stt_available():
            return {"ok": False, "error": "Local speech model or transcription engine unavailable.", "text": ""}

        suffix = Path(filename or "recording.webm").suffix or ".webm"
        tmp_path = None
        t0 = time.perf_counter()
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                tf.write(audio_bytes)
                tmp_path = Path(tf.name)

            model = self._get_model()
            lang_arg = None if not language or language in ("auto", "Tanglish") else ("ta" if language.lower().startswith("ta") else "en")
            segments, info = model.transcribe(
                str(tmp_path),
                language=lang_arg,
                vad_filter=True,
                beam_size=1,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if not text:
                return {
                    "ok": True,
                    "text": "",
                    "empty": True,
                    "language": getattr(info, "language", "unknown"),
                    "duration_ms": elapsed_ms,
                }
            return {
                "ok": True,
                "text": text,
                "empty": False,
                "language": getattr(info, "language", "en"),
                "language_probability": round(float(getattr(info, "language_probability", 0.0)), 3),
                "duration_ms": elapsed_ms,
            }
        except Exception as exc:
            return {"ok": False, "error": f"Transcription failed: {exc}", "text": ""}
        finally:
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass

    def synthesize_wav(self, text: str, rate: int = 0) -> bytes:
        """Synthesize local speech to WAV bytes using Windows System.Speech (offline, zero external API)."""
        clean = (text or "").strip()[:3000]
        if not clean or os.name != "nt":
            return b""
        safe_rate = max(-5, min(5, int(rate)))
        tmp_wav = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tf:
                tmp_wav = Path(tf.name)
            # Pass text as data so speech never becomes part of the PowerShell program.
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "try { $s.Rate = [int]$env:TF_SPEECH_RATE; "
                "$s.SetOutputToWaveFile($env:TF_SPEECH_OUTPUT); "
                "$s.Speak($env:TF_SPEECH_TEXT) } finally { $s.Dispose() }"
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                env={**os.environ, "TF_SPEECH_RATE": str(safe_rate), "TF_SPEECH_OUTPUT": str(tmp_wav),
                     "TF_SPEECH_TEXT": clean},
                check=True, capture_output=True, timeout=40, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            return tmp_wav.read_bytes() if tmp_wav.exists() else b""
        except Exception:
            return b""
        finally:
            if tmp_wav and tmp_wav.exists():
                try:
                    tmp_wav.unlink(missing_ok=True)
                except Exception:
                    pass
