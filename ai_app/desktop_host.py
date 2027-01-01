"""Desktop-owned Uvicorn lifetime. No HTTP management endpoints."""
import ctypes
from ctypes import wintypes
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
import uvicorn


def contain_children():
    # Closing the last job handle (including on a crash) releases this host's children.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        return
    handle = wintypes.HANDLE(job)
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION on Windows x64
    limits = ctypes.create_string_buffer(144)
    wintypes.DWORD.from_buffer(limits, 16).value = 0x2000  # KILL_ON_JOB_CLOSE
    if not (ctypes.sizeof(ctypes.c_void_p) == 8 and
            kernel.SetInformationJobObject(handle, 9, limits, len(limits)) and
            kernel.AssignProcessToJobObject(handle, wintypes.HANDLE(-1))):
        kernel.CloseHandle(handle)
        logging.warning("Process containment unavailable. Using normal shutdown.")


def main(session, address, port):
    if not re.fullmatch("[a-f0-9]{32}", session):
        raise ValueError("Invalid desktop session")
    root = Path(os.environ["LOCALAPPDATA"]) / "ThinkFrame AI" / "Sessions" / session
    lease = root / "lease"
    if not lease.is_file() or (root / "stop").exists():
        return
    contain_children()
    from .api import app, engine, generation_state
    server = uvicorn.Server(uvicorn.Config(app, host=address, port=int(port), log_level="warning", timeout_graceful_shutdown=10))
    ended = threading.Event()

    def supervise():
        last_use = time.monotonic()
        unloaded = False
        previous = time.time()
        resume_until = 0
        while not ended.wait(1):
            try:
                try:
                    expired = time.time() - lease.stat().st_mtime > 90
                except FileNotFoundError:
                    expired = True
                # Windows may resume this thread before the WebView timer renews its lease.
                now = time.time()
                if now - previous > 30:
                    resume_until = time.monotonic()+30
                    last_use = time.monotonic()
                previous = now
                stopping = (expired and time.monotonic()>=resume_until) or (root / "stop").exists()
                try:
                    minutes = int((root / "idle").read_text("ascii"))
                except (OSError, ValueError):
                    minutes = 0
                busy = bool(generation_state.status()["request_id"])
                locked = engine.workload.acquire(blocking=False)
                try:
                    if busy or not locked or not server.started:
                        last_use = time.monotonic()
                    elif stopping and generation_state.drain_when_idle():
                        # Admission is now closed and no inference owns the worker.
                        # A hung ASGI shutdown or non-daemon thread must not keep
                        # the next desktop session blocked forever.
                        def finish_drain():
                            time.sleep(35)
                            os._exit(0)
                        threading.Thread(target=finish_drain, daemon=True).start()
                        server.should_exit = True
                        try:
                            (root / "state").write_text("draining", "ascii")
                        except OSError:
                            logging.warning("Could not publish drain state")
                        return
                    elif not minutes:
                        last_use = time.monotonic()
                    elif engine._proc is None or engine._proc.poll() is not None:
                        unloaded = True
                    elif unloaded:
                        unloaded = False
                        last_use = time.monotonic()
                    elif minutes > 0 and time.monotonic() - last_use >= minutes * 60:
                        engine.stop()
                        unloaded = True
                finally:
                    if locked:
                        engine.workload.release()
                state = "busy" if busy or not locked else "ready" if server.started else "starting"
                status = root / "state"
                if not status.exists() or status.read_text("ascii") != state:
                    status.write_text(state, "ascii")
            except OSError:
                logging.warning("Desktop status temporarily unavailable")

    (root / "pid").write_text(str(os.getpid()), "ascii")
    threading.Thread(target=supervise, daemon=True).start()
    try:
        server.run()
    finally:
        ended.set()
        with engine.workload:
            engine.stop()
        (root / "ended").touch()


if __name__ == "__main__":
    main(*sys.argv[1:])

