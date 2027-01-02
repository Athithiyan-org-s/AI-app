"""Native llama.cpp CUDA persistent inference engine with recovery & telemetry."""
from __future__ import annotations

from . import model_policy as policy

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
        self._resident_stamp = None
        self._resident_role = None
        self._active_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._cancelled_request_ids: set[str] = set()
        self._active_response: httpx.Response | None = None
        self._active_request_id: str = ""
        self.telemetry = InferenceTelemetry()
        hw = detect_hardware()
        self.telemetry.cpu_threads = max(4, min(hw.physical_cores or 8, 12))

    def is_running(self) -> bool:
        worker = self._proc
        if worker is None or worker.poll() is not None or self.telemetry.status == "starting":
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

    def ensure_resident(self,path,optimizer,request_id="",projector=None,minimum=1024):
        with self.workload:
            if request_id and self.cancelled(request_id):
                raise InterruptedError
            same = self.telemetry.model_path==str(path) and (
                not projector or self.telemetry.mmproj_path==str(projector))
            if same and self._resident_stamp==policy.stamp(path) and self.telemetry.context_length>=minimum:
                for _ in range(2):
                    if self.is_running():
                        return
                    if self.cancelled(request_id):
                        raise InterruptedError
                    if not self._proc or self._proc.poll() is not None:
                        break
                    time.sleep(.15)
            spec=next((s for s in policy.manifest(self.config).values() if path==s.path(self.config)),None)
            if spec is None or policy.cooling(spec.role):
                raise RuntimeError("Unavailable model")
            while policy.failures and policy.failures[0]<time.monotonic()-300:
                policy.failures.popleft()
            if len(policy.failures)>=len(policy.FALLBACKS):
                raise RuntimeError("Inference recovery paused")
            try:
                self.start(path,mmproj_path=projector,request_id=request_id,minimum=minimum)
            except InterruptedError:
                raise
            except Exception as exc:
                if not isinstance(exc,MemoryError):
                    policy.record(spec.role,"failed")
                else:
                    policy.record(spec.role,"discovered")
                if self._proc and self.telemetry.status=="starting":
                    self.stop()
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
        minimum: int = 1024,
        cpu_retry: bool = False,
    ) -> dict[str, Any]:
        with self.workload, self._lock:
            if request_id and self.cancelled(request_id):
                raise InterruptedError
            from .hf_manager import HuggingFaceManager
            registry = HuggingFaceManager(self.config)
            instruct = registry.find_primary_instruct_gguf()
            approved=registry.language_models()
            role=next((role for role,path in approved.items() if path==model_path),None)
            if not role:
                raise ValueError("Model is outside the approved local inventory.")
            if mmproj_path and (model_path != instruct or mmproj_path != registry.find_mmproj_gguf()):
                raise ValueError("Incompatible vision projector.")
            spec=policy.manifest(self.config)[role]
            if minimum>spec.context:
                raise MemoryError("Request exceeds the practical context")
            info=policy.verify(self.config,spec,lambda:self.cancelled(request_id))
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
                and self._resident_stamp == policy.stamp(model_path)
                and ctx_size>=minimum and not cpu_retry
            ):
                return {"reused": True, "telemetry": self.telemetry.to_dict()}

            if request_id and self.cancelled(request_id):
                raise InterruptedError
            hw=detect_hardware(memory_only=True)
            commit=policy.commit_free()
            reclaim_bytes = 0
            if self._proc is not None and self._proc.poll() is None:
                try:
                    import psutil
                    reclaim_bytes = psutil.Process(self._proc.pid).memory_info().rss
                except Exception:
                    reclaim_bytes = 0
            hw_proj = hw
            if reclaim_bytes > 0:
                from dataclasses import replace as _dc_replace
                hw_proj = _dc_replace(hw, ram_available_bytes=hw.ram_available_bytes + reclaim_bytes)
            cfg=policy.admission(spec,hw_proj,commit + (reclaim_bytes // policy.MIB if commit is not None else 0) if commit is not None else None,minimum,
                  (mmproj_path.stat().st_size//policy.MIB+256) if mmproj_path else 0,cpu_retry)
            ctx_size=min(ctx_size,cfg["ctx_size"])
            if ctx_size<minimum:
                raise MemoryError("Insufficient context")
            self.stop()
            n_gpu_layers=min(n_gpu_layers,cfg["n_gpu_layers"])
            batch_size=min(batch_size,cfg["batch_size"])
            threads=threads or cfg["threads"]
            flash_attn=flash_attn and cfg["flash_attn"] and n_gpu_layers>0
            kv_type=cfg["kv_type"] if flash_attn else "f16"
            policy.log.info("request=%s role=%s ram=%d commit=%s gpu=%d ctx=%d layers=%d batch=%d",
                request_id,role,hw.ram_available_bytes//policy.MIB,commit,hw.gpu_vram_free_mb,ctx_size,n_gpu_layers,batch_size)
            self._resident_role=role
            self._resident_stamp=policy.stamp(model_path)
            policy.record(role,"loading")
            if request_id and self.cancelled(request_id):
                raise InterruptedError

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
            flags=policy.runtime_flags(exe,exe.stat().st_mtime_ns)
            if "--ubatch-size" in flags:
                cmd.extend(["--ubatch-size",str(min(128,batch_size))])
            if "--mmap" in flags:
                cmd.append("--mmap")
            if flash_attn and (not flags or "--flash-attn" in flags):
                cmd.extend(["-fa", "on"])
            elif flash_attn:
                kv_type="f16"
                self.telemetry.kv_type=kv_type
                self.telemetry.flash_attention=False
            if flags and "--cache-prompt" not in flags:
                cmd.remove("--cache-prompt")
            if flags and not {"--cache-type-k","--cache-type-v"}<=flags:
                kv_type="f16"
                self.telemetry.kv_type=kv_type
            if kv_type and kv_type != "f16":
                cmd.extend(["-ctk", kv_type, "-ctv", kv_type])
            if mmproj_path and mmproj_path.exists():
                if cfg.get("cpu_projector"):
                    if "--no-mmproj-offload" not in flags:
                        raise MemoryError("CPU projector placement is unavailable")
                    cmd.append("--no-mmproj-offload")
                cmd.extend(["--mmproj", str(mmproj_path)])

            log_dir = self.config.hf_root / "cache"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = open(log_dir / "llama_server.log", "w", encoding="utf-8")

            creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            try:
                if request_id and self.cancelled(request_id):
                    raise InterruptedError
                import socket
                with socket.socket() as probe:
                    probe.settimeout(.3)
                    if probe.connect_ex(("127.0.0.1",self.config.llama_port))==0:
                        raise RuntimeError("Inference port is already occupied")
                self._proc=subprocess.Popen(cmd,stdout=log_file,stderr=subprocess.STDOUT,
                                            creationflags=creation_flags)
            finally:
                log_file.close()
            deadline = deadline or time.monotonic() + (160 if role==policy.CODER else 75)
            while time.monotonic() < deadline:
                if request_id and self.cancelled(request_id):
                    self.stop()
                    raise InterruptedError
                if self._proc.poll() is not None:
                    self.telemetry.status = "error"
                    err_tail = (log_dir / "llama_server.log").read_text(encoding="utf-8", errors="ignore")[-1200:]
                    self.telemetry.last_error = f"llama-server exited prematurely: {err_tail}"
                    # Auto-recovery fallback if CUDA OOM or flash-attn issue
                    if any(term in err_tail.lower() for term in ("out of memory","cuda","failed to allocate","alloc_buffer failed")) and n_gpu_layers > 0 and not cpu_retry:
                        return self.start(
                            model_path,
                            mmproj_path=mmproj_path,
                            n_gpu_layers=0, request_id=request_id, deadline=deadline, kv_type="f16",
                            ctx_size=max(minimum,2048),minimum=minimum,cpu_retry=True,
                            threads=threads,
                            batch_size=64,
                            flash_attn=False,
                        )
                    raise RuntimeError(self.telemetry.last_error)
                try:
                    r = self._client.get(f"{self.base_url}/health", timeout=1.0)
                    if r.status_code == 200:
                        from .context_manager import clear_token_cache
                        clear_token_cache()
                        policy.record(role,"loaded")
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
                if self._resident_role and not policy.cooling(self._resident_role):
                    policy.record(self._resident_role,"unloading")
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                if self._proc.poll() is None:
                    self._proc.wait(timeout=5)
                self._proc = None
                import socket
                for _ in range(12):
                    with socket.socket() as probe:
                        probe.settimeout(0.15)
                        if probe.connect_ex(("127.0.0.1", self.config.llama_port)) != 0:
                            break
                    time.sleep(0.15)
            if self._resident_role and not policy.cooling(self._resident_role):
                policy.record(self._resident_role,"discovered")
            self._resident_role=None
            self._resident_stamp=None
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
        reasoning_budget_tokens: int | None = None,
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
        if reasoning_budget_tokens is not None:
            payload["reasoning_budget_tokens"] = reasoning_budget_tokens
        if stop:
            payload["stop"] = stop
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        tool_buffers: dict[int, dict[str, str]] = {}
        slow = self._resident_role==policy.CODER or self.telemetry.gpu_layers_loaded==0
        stall_timeout_s=max(stall_timeout_s,120 if slow else 60 if self._resident_role==policy.DEEP else 30)
        max_dur_s=float(max(480 if slow else 240 if self._resident_role==policy.DEEP else 30,self.config.inference_timeout))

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
                            except json.JSONDecodeError as exc:
                                raise RuntimeError("Invalid inference stream frame") from exc

                            now = time.time()
                            last_raw_ts = now
                            self.telemetry.last_token_ts = now

                            choices = chunk.get("choices") or []
                            if choices:
                                if choices[0].get("finish_reason"):
                                    finish_reason = str(choices[0]["finish_reason"])
                                delta = choices[0].get("delta") or {}
                                # Private tokens prove liveness and feed safe server-side summaries; never forward raw traces.
                                r_text = delta.get("reasoning_content") or delta.get("reasoning")
                                if r_text:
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
