"""Native llama.cpp CUDA persistent inference engine with recovery & telemetry."""
from __future__ import annotations

import json
from contextlib import nullcontext
import os
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import httpx

from .config import AppConfig, CONFIG, detect_hardware


@dataclass
class InferenceTelemetry:
    engine: str = "llama.cpp (CUDA)"
    engine_version: str = ""
    active_model: str = ""
    model_path: str = ""
    quantization: str = ""
    mmproj_path: str = ""
    status: str = "stopped"  # stopped | starting | ready | busy | error
    gpu_layers_loaded: int = 0
    total_layers: int = 0
    context_length: int = 8192
    kv_type: str = "q8_0"
    cpu_threads: int = 8
    flash_attention: bool = True
    load_time_ms: int = 0
    last_context_prep_ms: float = 0.0
    last_ttft_ms: float = 0.0
    last_prompt_tps: float = 0.0
    last_gen_tps: float = 0.0
    last_prompt_tokens: int = 0
    last_generated_tokens: int = 0
    last_duration_ms: int = 0
    last_retry_count: int = 0
    last_intent: str = ""
    last_reasoning_effort: str = ""
    prompt_cache_hits: int = 0
    total_requests: int = 0
    last_finish_reason: str = ""
    last_error: str = ""
    active_request_id: str = ""
    current_stage: str = "idle"  # idle | connecting | generating | stalled | cancelled | completed | failed
    last_token_ts: float = 0.0
    last_visible_ts: float = 0.0
    cancellation_status: str = "none"
    cleanup_status: str = "clean"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LlamaCppEngine:
    def __init__(self, config: AppConfig = CONFIG):
        self.config = config
        self.base_url = f"http://127.0.0.1:{self.config.llama_port}"
        self._proc: subprocess.Popen | None = None
        self.workload = threading.RLock()
        self._lock = threading.RLock()
        self._client = httpx.Client(timeout=httpx.Timeout(self.config.inference_timeout, connect=5),
                                    trust_env=False, limits=httpx.Limits(max_keepalive_connections=4))
        self._healthy_until = 0.0
        self._failed_loads = {}
        self._active_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._cancelled_request_ids: set[str] = set()
        self._active_response: httpx.Response | None = None
        self._active_request_id: str = ""
        self.telemetry = InferenceTelemetry()
        hw = detect_hardware()
        self.telemetry.cpu_threads = max(4, min(hw.physical_cores or 8, 12))

    def is_running(self) -> bool:
        if self._proc is None or self._proc.poll() is not None or self.telemetry.status == "starting":
            return False
        try:
            if time.monotonic() < self._healthy_until:
                return True
            if self._client.get(f"{self.base_url}/health", timeout=1.5).status_code == 200:
                self._healthy_until = time.monotonic() + 0.75
                return True
            return False
        except Exception:
            return False

    def cancelled(self, request_id: str) -> bool:
        with self._active_lock:
            return request_id in self._cancelled_request_ids

    def ensure_resident(self, path: Path, optimizer, request_id: str = "", projector=None):
        """Serialize acquisition with warm-up. Reuse the actual allocation, including OOM fallback."""
        with self.workload:
            if request_id and self.cancelled(request_id):
                raise InterruptedError
            compatible = self.telemetry.model_path == str(path) and (
                not projector or self.telemetry.mmproj_path == str(projector))
            if compatible:
                # A busy health endpoint can time out while the process remains healthy.
                for attempt in range(3):
                    if request_id and self.cancelled(request_id):
                        raise InterruptedError
                    if self.is_running():
                        return
                    if self._proc is None or self._proc.poll() is not None:
                        break
                    if attempt < 2:
                        time.sleep(0.15)
            key = (path, projector)
            if self._failed_loads.get(key, 0) > time.monotonic():
                raise RuntimeError("Model cooling down after failed initialization")
            previous = self.telemetry.to_dict() if self.is_running() else None
            defaults = optimizer.recommend_defaults(model_size_mb=path.stat().st_size // (1024 * 1024))
            try:
                self.start(path, mmproj_path=projector, request_id=request_id,
                           **{k: defaults[k] for k in ("ctx_size", "n_gpu_layers", "threads",
                               "batch_size", "flash_attn", "kv_type") if k in defaults})
                self._failed_loads.pop(key, None)
            except InterruptedError:
                raise
            except Exception:
                self._failed_loads[key] = time.monotonic() + 30
                if previous and previous["model_path"] and not self.is_running():
                    self.start(Path(previous["model_path"]), request_id=request_id,
                               mmproj_path=Path(previous["mmproj_path"]) if previous["mmproj_path"] else None,
                               ctx_size=previous["context_length"], n_gpu_layers=previous["gpu_layers_loaded"],
                               flash_attn=previous["flash_attention"], kv_type=previous["kv_type"])
                raise

    def start(
        self,
        model_path: Path,
        *,
        mmproj_path: Path | None = None,
        n_gpu_layers: int = 99,
        ctx_size: int = 8192,
        threads: int | None = None,
        batch_size: int = 512,
        flash_attn: bool = True,
        kv_type: str = "q8_0",
        request_id: str = "",
        deadline: float | None = None,
    ) -> dict[str, Any]:
        with self.workload, self._lock:
            if request_id and self.cancelled(request_id):
                raise InterruptedError
            from .hf_manager import HuggingFaceManager
            registry = HuggingFaceManager(self.config)
            instruct = registry.find_primary_instruct_gguf()
            if model_path not in (instruct, registry.find_reasoning_gguf()):
                raise ValueError("Model is outside the approved local inventory.")
            if mmproj_path and (model_path != instruct or mmproj_path != registry.find_mmproj_gguf()):
                raise ValueError("Incompatible vision projector.")
            from .gguf_info import inspect_gguf
            info = inspect_gguf(model_path)
            limit = info.get("context_limit")
            if isinstance(limit, int) and limit > 0:
                ctx_size = min(ctx_size, limit)
            vocab = info.get("vocabulary_size")
            for token in ("bos", "eos"):
                index = info.get(f"tokenizer.ggml.{token}_token_id")
                if vocab and index is not None and not 0 <= index < vocab:
                    raise ValueError("Invalid special token metadata.")
            if self.telemetry.status == "busy":
                raise RuntimeError("Wait for active inference before switching models.")
            exe = self.config.llama_server_exe()
            if not exe or not exe.exists():
                self.telemetry.status = "error"
                self.telemetry.last_error = "llama-server.exe not found in binaries directory."
                raise FileNotFoundError(self.telemetry.last_error)

            if not model_path.exists():
                self.telemetry.status = "error"
                self.telemetry.last_error = f"Model file not found: {model_path}"
                raise FileNotFoundError(self.telemetry.last_error)

            # Reuse existing running server if same model & config
            if (
                self.is_running()
                and self.telemetry.model_path == str(model_path)
                and self.telemetry.mmproj_path == (str(mmproj_path) if mmproj_path else "")
                and self.telemetry.context_length == ctx_size
                and self.telemetry.kv_type == kv_type
            ):
                return {"reused": True, "telemetry": self.telemetry.to_dict()}

            if request_id and self.cancelled(request_id):
                raise InterruptedError
            self.stop()

            t0 = time.perf_counter()
            self.telemetry.status = "starting"
            self.telemetry.active_model = model_path.name
            self.telemetry.model_path = str(model_path)
            self.telemetry.mmproj_path = str(mmproj_path) if mmproj_path else ""
            self.telemetry.context_length = ctx_size
            self.telemetry.kv_type = kv_type
            self.telemetry.cpu_threads = threads or self.telemetry.cpu_threads
            self.telemetry.flash_attention = flash_attn
            self.telemetry.gpu_layers_loaded = n_gpu_layers

            cmd = [
                str(exe),
                "-m", str(model_path),
                "--host", "127.0.0.1",
                "--port", str(self.config.llama_port),
                "-c", str(ctx_size),
                "-ngl", str(n_gpu_layers),
                "-t", str(self.telemetry.cpu_threads),
                "-b", str(batch_size),
                "--parallel", "1",
                "--cache-prompt",
            ]
            if flash_attn:
                cmd.extend(["-fa", "on"])
            if kv_type and kv_type != "f16":
                cmd.extend(["-ctk", kv_type, "-ctv", kv_type])
            if mmproj_path and mmproj_path.exists():
                cmd.extend(["--mmproj", str(mmproj_path)])

            log_dir = self.config.hf_root / "cache"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = open(log_dir / "llama_server.log", "w", encoding="utf-8")

            creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            self._proc = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=creation_flags,
            )

            log_file.close()
            deadline = deadline or time.monotonic() + 60
            while time.monotonic() < deadline:
                if request_id and self.cancelled(request_id):
                    self.stop()
                    raise InterruptedError
                if self._proc.poll() is not None:
                    self.telemetry.status = "error"
                    err_tail = (log_dir / "llama_server.log").read_text(encoding="utf-8", errors="ignore")[-1200:]
                    self.telemetry.last_error = f"llama-server exited prematurely: {err_tail}"
                    # Auto-recovery fallback if CUDA OOM or flash-attn issue
                    if ("out of memory" in err_tail.lower() or "cuda" in err_tail.lower()) and n_gpu_layers > 20:
                        return self.start(
                            model_path,
                            mmproj_path=mmproj_path,
                            n_gpu_layers=20, request_id=request_id, deadline=deadline, kv_type=kv_type,
                            ctx_size=min(ctx_size, 2048),
                            threads=threads,
                            batch_size=256,
                            flash_attn=False,
                        )
                    raise RuntimeError(self.telemetry.last_error)
                try:
                    r = self._client.get(f"{self.base_url}/health", timeout=1.0)
                    if r.status_code == 200:
                        from .context_manager import clear_token_cache
                        clear_token_cache()
                        self.telemetry.status = "ready"
                        self._healthy_until = time.monotonic() + 0.75
                        self.telemetry.load_time_ms = int((time.perf_counter() - t0) * 1000)
                        self.telemetry.last_error = ""
                        return {"reused": False, "telemetry": self.telemetry.to_dict()}
                except Exception:
                    pass
                time.sleep(0.35)

            self.stop()
            self.telemetry.status = "error"
            self.telemetry.last_error = "Timed out waiting for llama-server health check."
            raise TimeoutError(self.telemetry.last_error)

    def stop(self) -> None:
        with self.workload, self._lock:
            self._healthy_until = 0.0
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None
            self.telemetry.status = "stopped"

    def cancel_active(self, request_id: str | None = None) -> bool:
        """Cancel the active inference stream and close its socket so llama-server stops immediately."""
        with self._active_lock:
            if request_id:
                if len(self._cancelled_request_ids) > 64:
                    self._cancelled_request_ids.clear()
                self._cancelled_request_ids.add(request_id)
            if request_id and self._active_request_id and request_id != self._active_request_id:
                return True
            if request_id and not self._active_request_id:
                return True
            self._cancel_event.set()
            self.telemetry.cancellation_status = "requested"
            resp = self._active_response
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        return True

    def stream_chat(self, messages, **options):
        with self.workload:
            yield from self._stream_chat(messages, **options)

    def _stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.4,
        top_p: float = 0.92,
        top_k: int = 40,
        min_p: float = 0.05,
        repeat_penalty: float = 1.08,
        stop: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        request_id: str = "",
        stall_timeout_s: float = 25.0,
    ) -> Iterator[dict[str, Any]]:
        """Stream OpenAI-compatible chat completions with watchdog and real socket cancellation."""
        if not self.is_running():
            raise RuntimeError("Inference engine is not running.")

        req_id = request_id or f"req_{int(time.time() * 1000)}"
        with self._active_lock:
            if self._active_request_id:
                raise RuntimeError("Inference slot is busy.")
            cancelled_before_start = req_id in self._cancelled_request_ids
            if not cancelled_before_start:
                self._cancel_event.clear()
                self._active_request_id = req_id
                self._active_response = None
        if cancelled_before_start:
            yield {"type": "cancelled"}
            return

        self.telemetry.status = "busy"
        self.telemetry.active_request_id = req_id
        self.telemetry.current_stage = "connecting"
        self.telemetry.cancellation_status = "none"
        self.telemetry.cleanup_status = "active"
        self.telemetry.total_requests += 1

        t_start = time.perf_counter()
        wall_start = time.time()
        last_progress_ts = wall_start
        reasoning_started = False
        last_raw_ts = wall_start
        last_visible_ts = wall_start
        self.telemetry.last_token_ts = wall_start
        self.telemetry.last_visible_ts = wall_start

        first_token_time: float | None = None
        prompt_tokens = 0
        gen_tokens = 0
        prompt_tps = 0.0
        gen_tps = 0.0
        saw_done = False
        finish_reason = ""
        cancelled = False
        stall_reason = ""
        whitespace_streak = 0
        stream_done = threading.Event()

        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "stream": True,
            "cache_prompt": True,
        }
        if stop:
            payload["stop"] = stop
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        tool_buffers: dict[int, dict[str, str]] = {}
        max_dur_s = float(max(30, self.config.inference_timeout))

        def _watchdog() -> None:
            nonlocal stall_reason
            while not stream_done.wait(1.0):
                if self._cancel_event.is_set():
                    return
                now = time.time()
                if finish_reason or saw_done:
                    return
                if now - wall_start > max_dur_s:
                    stall_reason = f"execution deadline ({int(max_dur_s)}s) exceeded"
                elif first_token_time is None and not reasoning_started and (now - wall_start) > max(45.0, stall_timeout_s):
                    stall_reason = "no initial token received"
                elif (first_token_time is not None or reasoning_started) and (now - last_raw_ts) > stall_timeout_s:
                    stall_reason = f"stream inactive for {int(now - last_raw_ts)}s"
                elif (first_token_time is not None or reasoning_started) and (now - last_progress_ts) > max(30.0, stall_timeout_s + 5.0):
                    stall_reason = f"no inference progress for {int(now - last_progress_ts)}s"
                if stall_reason:
                    with self._active_lock:
                        r_ref = self._active_response
                    if r_ref is not None:
                        try:
                            r_ref.close()
                        except Exception:
                            pass
                    return

        wd_thread = threading.Thread(target=_watchdog, daemon=True)
        wd_thread.start()

        try:
            with nullcontext(self._client) as client:
                with client.stream("POST", f"{self.base_url}/v1/chat/completions", json=payload,
                                   timeout=httpx.Timeout(max_dur_s, connect=5, read=min(max_dur_s, max(45.0, stall_timeout_s)))) as resp:
                    with self._active_lock:
                        self._active_response = resp
                    if resp.status_code != 200:
                        body = resp.read().decode("utf-8", errors="ignore")
                        raise RuntimeError(f"llama-server HTTP {resp.status_code}: {body[:400]}")

                    try:
                        for raw_line in resp.iter_lines():
                            if self._cancel_event.is_set():
                                cancelled = True
                                finish_reason = "cancelled"
                                yield {"type": "cancelled"}
                                break
                            if stall_reason:
                                break
                            if not raw_line or not raw_line.startswith("data:"):
                                continue
                            data_str = raw_line[5:].strip()
                            if data_str == "[DONE]":
                                saw_done = True
                                break
                            try:
                                chunk = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue

                            now = time.time()
                            last_raw_ts = now
                            self.telemetry.last_token_ts = now

                            choices = chunk.get("choices") or []
                            if choices:
                                if choices[0].get("finish_reason"):
                                    finish_reason = str(choices[0]["finish_reason"])
                                delta = choices[0].get("delta") or {}
                                # Private tokens prove liveness but must never enter events or history.
                                if delta.get("reasoning_content") or delta.get("reasoning"):
                                    last_progress_ts = now
                                    if not reasoning_started and first_token_time is None:
                                        reasoning_started = True
                                        yield {"type": "reasoning"}
                                content = delta.get("content")
                                if content is not None and content != "":
                                    if first_token_time is None:
                                        first_token_time = time.perf_counter()
                                        self.telemetry.last_ttft_ms = round((first_token_time - t_start) * 1000, 1)
                                        self.telemetry.current_stage = "generating"
                                    if content.strip():
                                        whitespace_streak = 0
                                        last_progress_ts = last_visible_ts = now
                                        self.telemetry.last_visible_ts = now
                                    else:
                                        whitespace_streak += 1
                                        if whitespace_streak >= 80:
                                            stall_reason = "repeated whitespace loop detected"
                                            break
                                    yield {"type": "delta", "text": content}
                                for tc in delta.get("tool_calls") or []:
                                    last_progress_ts = last_visible_ts = now
                                    self.telemetry.last_visible_ts = now
                                    idx = int(tc.get("index", 0))
                                    buf = tool_buffers.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "name": "", "arguments": ""})
                                    fn = tc.get("function") or {}
                                    if fn.get("name"):
                                        buf["name"] += fn["name"]
                                    if fn.get("arguments"):
                                        buf["arguments"] += fn["arguments"]

                            timings = chunk.get("timings")
                            if isinstance(timings, dict):
                                prompt_tokens = int(timings.get("prompt_n", prompt_tokens) or prompt_tokens)
                                gen_tokens = int(timings.get("predicted_n", gen_tokens) or gen_tokens)
                                prompt_tps = float(timings.get("prompt_per_second", prompt_tps) or prompt_tps)
                                gen_tps = float(timings.get("predicted_per_second", gen_tps) or gen_tps)
                                if timings.get("cache_n", 0) > 0:
                                    self.telemetry.prompt_cache_hits += 1

                            usage = chunk.get("usage")
                            if isinstance(usage, dict):
                                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or prompt_tokens)
                                gen_tokens = int(usage.get("completion_tokens", gen_tokens) or gen_tokens)
                    except Exception:
                        if self._cancel_event.is_set():
                            cancelled = True
                            finish_reason = "cancelled"
                            yield {"type": "cancelled"}
                        elif not (stall_reason or finish_reason or saw_done):
                            raise

            if not (cancelled or stall_reason or finish_reason or saw_done):
                if self._cancel_event.is_set():
                    cancelled = True
                    finish_reason = "cancelled"
                    yield {"type": "cancelled"}
                else:
                    yield {"type": "error", "code": "stream_interrupted", "message": "Model stream ended before completion."}
                    return
            if stall_reason and not cancelled:
                self.telemetry.current_stage = "stalled"
                self.telemetry.last_error = stall_reason
                self.telemetry.last_finish_reason = "stalled"
                yield {
                    "type": "error",
                    "code": "stalled",
                    "message": f"Generation interrupted: {stall_reason}. Partial response preserved.",
                }
                return

            duration_ms = int((time.perf_counter() - t_start) * 1000)
            self.telemetry.last_duration_ms = duration_ms
            self.telemetry.last_prompt_tokens = prompt_tokens
            self.telemetry.last_generated_tokens = gen_tokens
            self.telemetry.last_finish_reason = finish_reason or ("cancelled" if cancelled else "stop")
            self.telemetry.current_stage = "cancelled" if cancelled else "completed"
            if cancelled:
                self.telemetry.cancellation_status = "confirmed"
            if prompt_tps:
                self.telemetry.last_prompt_tps = round(prompt_tps, 2)
            if gen_tps:
                self.telemetry.last_gen_tps = round(gen_tps, 2)
            elif gen_tokens and duration_ms > 0:
                self.telemetry.last_gen_tps = round(gen_tokens / (duration_ms / 1000.0), 2)

            if not cancelled:
                for tc in tool_buffers.values():
                    if tc["name"]:
                        yield {"type": "tool_call", "id": tc["id"], "name": tc["name"], "arguments": tc["arguments"]}

            yield {
                "type": "stats",
                "stats": {
                    "request_id": req_id,
                    "ttft_ms": self.telemetry.last_ttft_ms,
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": gen_tokens,
                    "prompt_tps": self.telemetry.last_prompt_tps,
                    "gen_tps": self.telemetry.last_gen_tps,
                    "duration_ms": duration_ms,
                    "model": self.telemetry.active_model,
                    "finish_reason": self.telemetry.last_finish_reason,
                },
            }
        finally:
            stream_done.set()
            with self._active_lock:
                self._active_response = None
                if self._active_request_id == req_id:
                    self._active_request_id = ""
            self.telemetry.active_request_id = ""
            self.telemetry.current_stage = "idle"
            self.telemetry.cleanup_status = "clean"
            if self.is_running():
                self.telemetry.status = "ready"
            else:
                self.telemetry.status = "stopped"

    def yield_background_title(self) -> None:
        with self._active_lock:
            active = self._active_request_id
        if active and active.startswith("title-"):
            self.cancel_active(active)

    def complete_sync(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        parts: list[str] = []
        stats: dict[str, Any] = {}
        for ev in self.stream_chat(messages, max_tokens=max_tokens, temperature=temperature, request_id=request_id):
            if ev["type"] in ("cancelled", "error"):
                return {"text": "", "stats": stats}
            if ev["type"] == "delta":
                parts.append(ev["text"])
            elif ev["type"] == "stats":
                stats = ev["stats"]
        return {"text": "".join(parts), "stats": stats}
