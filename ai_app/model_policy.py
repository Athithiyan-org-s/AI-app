"""Local model manifest, admission and bounded recovery. Paths never come from chat input."""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import logging
import psutil
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import functools
import subprocess

from .config import detect_hardware
from .gguf_info import inspect_gguf

MIB = 1 << 20
INSTANT, REASON, GENERAL, DEEP, CODER = ("ministral-instruct","ministral-reasoning",
                                         "qwen3-instruct","qwen3-thinking","qwen3-coder-30b")


@dataclass(frozen=True)
class Model:
    role: str
    filename: str
    size: int
    layers: int
    context: int = 8192
    sha: str = ""
    architecture: str = ""

    def path(self,config):
        return config.hf_root / "models" / self.role / self.filename


def manifest(cfg):
    return {
        INSTANT:Model(INSTANT,cfg.default_instruct_file,2146497824,26),
        REASON:Model(REASON,cfg.default_reasoning_file,2146496256,26),
        GENERAL:Model(GENERAL,"Qwen3-4B-Instruct-2507-Q4_K_M.gguf",2497281120,36,8192,
                      "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597","qwen3"),
        DEEP:Model(DEEP,"Qwen3-4B-Thinking-2507-Q4_K_M.gguf",2497281152,36,8192,
                   "ddd52e18200baab281c5c46f70d544ce4d4fe4846eab1608f2fff48a64554212","qwen3"),
        CODER:Model(CODER,"Qwen3-Coder-30B-A3B-Instruct-UD-Q2_K_XL.gguf",11788590240,48,4096,
                    "3dee4686d756e8842aec638c5725666c76584edce76d71088732b52d2c5d7a45","qwen3moe")
    }


def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf8",dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data,f,indent=2)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


lock = threading.RLock()
health = {}
verified = {}
invalid = {}
failures = deque()
log = logging.getLogger("thinkframe.lifecycle")
log.setLevel(logging.INFO)
log.propagate = False


def diagnostics(cfg):
    with lock:
        if not log.handlers:
            try:
                folder=cfg.hf_root/"cache"
                folder.mkdir(exist_ok=True,parents=True)
                handler=RotatingFileHandler(folder/"lifecycle.log",maxBytes=1<<20,backupCount=3,encoding="utf8")
                handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
                log.addHandler(handler)
            except OSError:
                pass


def record(role,state):
    with lock:
        row=health.setdefault(role,{"failures":0,"until":0,"last_success":None})
        row["state"]=state
        if state=="failed":
            row["failures"]+=1
            row["until"]=time.monotonic()+min(300,20*2**min(row["failures"]-1,4))
            failures.append(time.monotonic())
        elif state=="ready":
            row.update(failures=0,until=0,last_success=time.time())


def cooling(role):
    return health.get(role,{}).get("until",0)>time.monotonic()


def stamp(path):
    stat=path.stat()
    return [stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_ino]


# Retain legacy metadata for persisted preferences and offline inventory only.
ACTIVE_FILES = {
    INSTANT: "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
    REASON: "Ministral-3-3B-Reasoning-2512-Q4_K_M.gguf",
}


def discovered(cfg,spec):
    if spec.role in (GENERAL,DEEP,CODER) or (spec.role in ACTIVE_FILES and ACTIVE_FILES[spec.role] != spec.filename):
        return False
    path=spec.path(cfg)
    try:
        if not path.is_file() or path.resolve()!=cfg.hf_root.resolve()/"models"/spec.role/spec.filename:
            return False
        return path.stat().st_size==spec.size and invalid.get(str(path))!=stamp(path)
    except OSError:
        return False


def verify(cfg,spec,cancelled):
    path=spec.path(cfg)
    if not discovered(cfg,spec):
        raise FileNotFoundError("Missing or incomplete model")
    before=stamp(path)
    info=inspect_gguf(path)
    if not info.get("metadata_available") or (spec.architecture and (
            info.get("general.architecture")!=spec.architecture or not info.get("chat_template_present"))):
        invalid[str(path)]=before
        raise ValueError("Incompatible model metadata")
    if not spec.sha:
        return info
    cache=cfg.hf_root/"configurations"/"model-integrity.json"
    try:
        data=json.loads(cache.read_text("utf8"))
        if not isinstance(data,dict):
            data={}
    except (ValueError,OSError):
        data={}
    key=str(path)
    entry=[before,spec.sha]
    if verified.get(key,data.get(key))!=entry:
        digest=hashlib.sha256()
        with path.open("rb") as f:
            while chunk:=f.read(4*MIB):
                if cancelled():
                    raise InterruptedError
                digest.update(chunk)
        if stamp(path)!=before or digest.hexdigest()!=spec.sha:
            invalid[key]=before
            raise ValueError("Model integrity mismatch")
        data[key]=entry
        try:
            atomic_json(cache,data)
        except OSError:
            pass
    verified[key]=entry
    return info


@functools.lru_cache(maxsize=2)
def runtime_flags(exe,modified):
    """Use advertised switches for optional memory optimizations, without loading weights."""
    try:
        result=subprocess.run([str(exe),"--help"],capture_output=True,timeout=8,
                              creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        return set(re.findall(r"--[a-z][a-z0-9-]+",(result.stdout+result.stderr).decode("utf8","replace")))
    except (OSError,subprocess.TimeoutExpired):
        return set()


def commit_free():
    if os.name!="nt":
        return None
    import ctypes
    from ctypes import wintypes
    class Memory(ctypes.Structure):
        _fields_=[("length",wintypes.DWORD),("load",wintypes.DWORD)]+[
            (k,ctypes.c_ulonglong) for k in ("physical","available","limit","free","virtual","address","extended")]
    state=Memory()
    state.length=ctypes.sizeof(state)
    return state.free//MIB if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)) else None


def admission(spec,hw,commit,minimum=1024,vision=0,cpu=False):
    """Budget in MiB after releasing the previous worker. Refuse unknown physical memory."""
    large=spec.role==CODER
    ram=hw.ram_available_bytes//MIB
    free=0 if cpu else max(0,min(hw.gpu_vram_total_mb,hw.gpu_vram_free_mb))
    if large and (commit is None or hw.disk_free_bytes<512*MIB):
        raise MemoryError("Insufficient storage or unknown commitment")
    weights=(spec.size+MIB-1)//MIB
    reserve=2048 if large else 1536
    for ctx in (8192,4096,2048):
        if ctx>spec.context or ctx<minimum:
            continue
        kv=ctx//4
        gpu_room=max(0,free-640-kv-vision)
        layers=min(spec.layers,int(spec.layers*gpu_room/(weights*1.18)))
        if layers==spec.layers:
            layers=99
        offload=int(weights*min(layers,spec.layers)/spec.layers*.80)
        required=weights-offload+kv+vision+768
        if ram<required+reserve or (commit is not None and commit<required+1024):
            continue
        batch=64 if large or cpu else 128 if layers<20 else 256
        return dict(ctx_size=ctx,n_gpu_layers=layers,batch_size=batch,
                    threads=max(2,min(hw.physical_cores or 8,8)),flash_attn=bool(layers),
                    kv_type="q8_0" if layers else "f16")
    # On runtimes with an explicit CPU projector switch, keep the projector
    # entirely on the host and reserve GPU space for the decoder and its cache.
    if spec.role==INSTANT and vision and minimum<=2048 and not cpu:
        kv = 256
        layers = min(spec.layers,int(spec.layers*max(0,free-640-kv)/(weights*1.18)))
        host = weights-int(weights*layers/spec.layers*.8)+vision+kv+512
        if layers and ram >= host+1280 and commit is not None and commit >= host+1536:
            return dict(ctx_size=2048,n_gpu_layers=layers,batch_size=64,
                        threads=max(2,min(hw.physical_cores or 8,8)),flash_attn=True,
                        kv_type="q8_0",cpu_projector=True)
    # A short, text-only 3B request can fit with a small microbatch.
    # Split KV between the GPU and host layers rather than charging the
    # entire cache to both physical memories; --mmap avoids full weight commit.
    if spec.role in (INSTANT, REASON) and minimum <= 2048 and not vision and not cpu:
        kv = 256  # 128 KiB/token, includes headroom for an f16 cache
        layers = min(spec.layers, int(spec.layers * max(0, free-640-kv)/(weights*1.18)))
        fraction = layers / spec.layers
        host = weights - int(weights*fraction*.80) + kv - int(kv*fraction*.75) + 512
        if fraction >= .65 and ram >= host + 1024 and (commit is None or commit >= host + 1024):
            return dict(ctx_size=2048, n_gpu_layers=layers, batch_size=64,
                        threads=max(2,min(hw.physical_cores or 8,8)),
                        flash_attn=True, kv_type="q8_0")
    log.info("deferred role=%s ram=%d commit=%s free_gpu=%d minimum=%d",
             spec.role, ram, commit, free, minimum)
    raise MemoryError("No safe model allocation")


def choose(route,prompt,requested,history=(),current=None):
    constraints=route.constraints
    intents=set(route.intents)
    technical=bool(intents & {"code_generation","code_review","code_debugging","application_development","programming"})
    design=bool(re.search(r"(?i)\b(?:software|system|backend|database|service|microservices?|api)\s+(?:architecture|design)\b",prompt))
    coding=technical or design or route.category=="coding_assistance" or bool(constraints.get("only_code"))
    turns=sum(len(t.get("content","")) for t in history[-3:]) if "follow_up" in intents else 0
    complexity=(int(len(prompt)+min(turns,1500)>600)+int(prompt.count("\n")>=6)
                +int("code_debugging" in intents)+int("Traceback (" in prompt or "\x60\x60\x60" in prompt)
                +int(len(constraints.get("subtasks",()))>2)+int(route.reasoning_effort=="deep")
                +int(len(set(re.findall(r"\b\w+\.(?:py|js|ts|cs|sql|rs|go|cpp)\b",prompt)))>=2))
    advanced=coding and (design or complexity>=3 or
        (complexity>=1 and re.search(r"(?i)\b(?:refactor|debug|race condition|multi.file|deadlock|architecture)\b",prompt)))
    if requested!="auto":
        return (INSTANT if requested == "instant" else REASON), "preference"
    elif route.context_strategy=="greeting":
        primary,reason=INSTANT,"greeting"
    elif constraints.get("sectioned"):
        primary,reason=GENERAL,"mixed"
    elif advanced:
        primary,reason=CODER,"advanced_code"
    elif coding or any(constraints.get(k) for k in ("target_language","professional","only_json",
            "exact_words","only_code","require_table","deliverable","source_analysis")) or intents & {
            "document_analysis","writing","professional_writing","translation","multilingual"}:
        primary,reason=GENERAL,"structured"
    elif route.needs_math or "logical_reasoning" in intents or route.model_role==REASON:
        primary,reason=(DEEP if complexity>=2 else REASON),"analysis"
    else:
        primary,reason=(current if current in (GENERAL,INSTANT) and turns else INSTANT),"conversation"
    override = os.getenv("THINKFRAME_ROUTE_" + reason.upper())
    if override in ACTIVE_FILES:
        return override, reason
    return (REASON if primary in (REASON, DEEP, CODER) else INSTANT), reason


FALLBACKS = {INSTANT: (REASON,), REASON: (INSTANT,)}


def bounded(name,default,upper):
    try:
        return min(upper,max(0,int(os.getenv("THINKFRAME_"+name,str(default)))))
    except ValueError:
        return default


class Execution:
    """Lives only inside an acquired workload lock. Never replay tools or a released answer."""
    def __init__(self,manager,engine,optimizer,request_id,primary,reason,minimum):
        from .recovery import Recovery
        self.engine,self.optimizer,self.request_id=engine,optimizer,request_id
        self.manager=manager
        self.primary,self.reason,self.minimum=primary,reason,minimum
        self.tried=set()
        self.remaining=bounded("ALTERNATIVE_ATTEMPTS",4,4)+1
        self.deadline=time.monotonic()+bounded("RECOVERY_SECONDS",300,600)
        self.recovery = Recovery(engine, request_id, self.deadline)
        self.role=None
        self.runtime_profile = {}
        self.effort = "auto"
        self.attempt=0
        self.load_ms=0
        self.corrections=bounded("CORRECTION_ATTEMPTS",2,4)
        self.attempt_id=None
        diagnostics(manager.config)

    def acquire(self,preferred=None):
        primary=preferred or self.primary
        if primary not in ACTIVE_FILES:
            raise RuntimeError("Unavailable model")
        inventory=self.manager.language_models()
        for role in (primary,*FALLBACKS[primary]):
            if self.engine.cancelled(self.request_id):
                raise InterruptedError
            if self.role==role and self.engine.is_running():
                return role
            if role in self.tried or not self.remaining or cooling(role) or role not in inventory:
                continue
            if self.tried and time.monotonic()>self.deadline:
                break
            if role==CODER and self.minimum>4096:
                continue
            if role==CODER and self.engine._resident_role!=CODER:
                hw=detect_hardware(memory_only=True)
                # Even after releasing our worker, leave unrelated processes alone.
                reclaim=0
                if self.engine._proc and self.engine._proc.poll() is None:
                    try:
                        reclaim=psutil.Process(self.engine._proc.pid).memory_info().rss//MIB
                    except (psutil.Error,OSError):
                        pass
                if hw.ram_available_bytes//MIB+reclaim<11000:
                    log.info("request=%s coder declined before switching: ram",self.request_id)
                    continue
            path=inventory[role]
            self.tried.add(role)
            self.remaining-=1
            try:
                started=time.monotonic()
                try:
                    self.engine.ensure_resident(path,self.optimizer,self.request_id,minimum=self.minimum)
                except MemoryError as exc:
                    # Resample once after transient pressure, retaining all admission limits.
                    if not self.recovery.wait(exc):
                        raise
                    self.engine.ensure_resident(path,self.optimizer,self.request_id,minimum=self.minimum)
                self.role=role
                self.load_ms+=round((time.monotonic()-started)*1000)
                log.info("request=%s role=%s reason=%s load_ms=%d",self.request_id,role,self.reason,
                         (time.monotonic()-started)*1000)
                return role
            except InterruptedError:
                raise
            except Exception as exc:
                log.info("request=%s role=%s admission=%s",self.request_id,role,type(exc).__name__)
        if self.engine.is_running() and self.engine._resident_role in inventory:
            self.role = self.engine._resident_role
            log.info("request=%s role=%s reason=resident_fallback", self.request_id, self.role)
            return self.role
        raise RuntimeError("No compatible execution profile")

    def reconsider(self):
        """Try another eligible worker only for a withheld failed candidate."""
        if not self.remaining or time.monotonic()>self.deadline:
            return
        previous=self.role
        self.role=None
        try:
            self.acquire()
        except RuntimeError:
            if self.engine._resident_role==previous and self.engine.is_running():
                self.role=previous
            else:
                raise

    def stream(self,messages,*,section_buffered=False,**kwargs):
        from .context_manager import count_tokens
        while True:
            if self.engine.cancelled(self.request_id):
                yield {"type":"cancelled"}
                return
            self.attempt+=1
            self.attempt_id=f"{self.request_id}:{self.attempt}"
            opts=dict(kwargs)
            ctx=self.engine.telemetry.context_length
            cost=sum(count_tokens(m["content"],self.engine.base_url)+10 for m in messages)+80
            available=ctx-cost
            error=None
            released=False
            finished=False
            if available>=min(64,opts["max_tokens"]):
                opts["max_tokens"]=min(available,opts["max_tokens"])
                self.runtime_profile = dict(output_budget=opts["max_tokens"], context_limit=ctx,
                                            reasoning_allocation="shared", temperature=opts.get("temperature"),
                                            reasoning_observed=False)
                if self.role in (REASON, DEEP):
                    # Reserve at least half the actual post-packing capacity for visible output.
                    share = {"low": 20, "medium": 30, "high": 40, "extra_high": 50}.get(self.effort, 30)
                    budget = min(max(0, opts["max_tokens"] - 128), opts["max_tokens"] * share // 100)
                    opts["reasoning_budget_tokens"] = budget
                    self.runtime_profile["reasoning_budget_tokens"] = budget
                record(self.role,"inference")
                try:
                    for event in self.engine.stream_chat(messages,**opts):
                        if event["type"]=="error":
                            error=event
                            break
                        if event["type"]=="cancelled":
                            yield event
                            return
                        if event["type"]=="delta" and event.get("text","").strip():
                            released=True
                        if event["type"]=="stats" and not released:
                            error={"type":"error","code":"empty_response","message":"No answer was generated."}
                            break
                        if event["type"]=="reasoning":
                            self.runtime_profile["reasoning_observed"] = True
                        event["attempt_id"]=self.attempt_id
                        if event["type"]=="stats":
                            finished=True
                        yield event
                    if error is None and released and finished:
                        record(self.role,"ready")
                        return
                except Exception as exc:
                    from .recovery import classify
                    fault = classify(exc)
                    code = {"memory":"out_of_memory","context":"context_limit",
                            "transport":"stream_interrupted"}.get(fault, "generation_failed")
                    error = {"type":"error","code":code,"message":"The response could not be completed."}
                    log.info("attempt=%s failure=%s",self.attempt_id,type(exc).__name__)
                finally:
                    if health.get(self.role,{}).get("state")=="inference":
                        record(self.role,"loaded")
            if self.engine.cancelled(self.request_id):
                yield {"type":"cancelled"}
                return
            if section_buffered and not finished:
                released=False
            if not released and error and error.get("code") == "context_limit":
                # Keep the prompt intact and reduce only the speculative output allowance.
                if opts["max_tokens"] > 64 and self.recovery.wait(error):
                    kwargs["max_tokens"] = max(64, opts["max_tokens"] // 2)
                    continue
                yield error
                return
            if error and error.get("code") == "generation_failed":
                yield error
                return
            if available>=64 and not released:
                record(self.role,"failed")
                if self.engine._proc is not None:
                    self.engine.stop()
            if not released and self.remaining and time.monotonic()<self.deadline:
                # A transport timeout does not invalidate the file identity stamp.
                self.role=None
                try:
                    if not self.recovery.wait(error or {"code":"stream_interrupted"}):
                        yield {"type":"error","code":"generation_failed","message":"The response could not be completed."}
                        return
                    yield {"type":"status","phase":"recovering","attempt_id":self.attempt_id}
                    self.acquire()
                    yield {"type":"status","phase":"preparing","attempt_id":self.attempt_id}
                    continue
                except InterruptedError:
                    yield {"type":"cancelled"}
                    return
                except RuntimeError:
                    pass
            yield error or {"type":"error","code":"stream_interrupted","message":"The response could not finish. Please retry."}
            return


shutdown = threading.Event()
monitor = {}


def supervise(cfg,engine,db,generation):
    """Sample idle resources only. No distributed transaction replay or forced process termination."""
    diagnostics(cfg)
    last_busy=time.monotonic()
    misses=0
    while not shutdown.wait(25):
        try:
            disk=cfg.hf_root.is_dir()
            monitor["storage"]=disk
            if db.is_postgres:
                monitor["database"]=db.check_connection()
            monitor["rss"]=psutil.Process().memory_info().rss//MIB
            monitor["commit"]=commit_free()
            busy=bool(generation.status().get("request_id"))
            if busy or not engine.workload.acquire(blocking=False):
                last_busy=time.monotonic()
                continue
            try:
                if engine._proc is None or generation.status().get("request_id"):
                    last_busy=time.monotonic()
                    continue
                hw=detect_hardware(memory_only=True)
                monitor.update(ram=hw.ram_available_bytes//MIB,gpu=hw.gpu_vram_free_mb,
                               disk_free=hw.disk_free_bytes//MIB)
                alive=engine._proc.poll() is None
                misses=0 if alive and engine.is_running() else misses+1
                idle=bounded("IDLE_MINUTES",0,1440)
                pressure=(0<monitor["ram"]<1152 or (monitor["commit"] is not None and monitor["commit"]<768)
                          or (hw.gpu_vram_total_mb>0 and monitor["gpu"]<128 and engine.telemetry.gpu_layers_loaded>0))
                if not disk or not alive or misses>=3 or pressure or (idle and time.monotonic()-last_busy>=idle*60):
                    log.info("unload storage=%s alive=%s pressure=%s missed=%d",disk,alive,pressure,misses)
                    engine.stop()
                    misses=0
                    last_busy=time.monotonic()
            finally:
                engine.workload.release()
        except Exception as exc:
            log.info("monitor failure=%s",type(exc).__name__)
