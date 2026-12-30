"""
Streaming UX for ThinkFrame AI.

Token streaming, status indicators, stop/regenerate/edit-resend functionality.
"""

from __future__ import annotations
import time
import threading
import queue
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Generator, List, Optional
from contextlib import contextmanager


class StreamStatus(Enum):
    IDLE = "idle"
    STARTING = "starting"
    STREAMING = "streaming"
    PAUSED = "paused"
    STOPPED = "stopped"
    COMPLETED = "completed"
    ERROR = "error"
    REGENERATING = "regenerating"


@dataclass
class StreamChunk:
    """A single chunk of streamed output."""
    text: str
    token_id: Optional[int] = None
    is_final: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamEvent:
    """Event emitted during streaming."""
    type: str  # "token", "status", "progress", "error", "done"
    data: Any = None
    timestamp: float = field(default_factory=time.time)


class StreamController:
    """
    Controls streaming generation with stop/pause/regenerate support.
    """

    def __init__(self):
        self._status = StreamStatus.IDLE
        self._status_lock = threading.Lock()
        self._stop_requested = False
        self._pause_event = threading.Event()
        self._pause_event.set()  # Not paused by default
        self._callbacks: List[Callable[[StreamEvent], None]] = []
        self._current_generation_id = 0
        self._lock = threading.Lock()

    @property
    def status(self) -> StreamStatus:
        with self._status_lock:
            return self._status

    @property
    def is_streaming(self) -> bool:
        return self.status in (StreamStatus.STREAMING, StreamStatus.PAUSED)

    @property
    def can_stop(self) -> bool:
        return self.is_streaming

    @property
    def can_pause(self) -> bool:
        return self.status == StreamStatus.STREAMING

    @property
    def can_resume(self) -> bool:
        return self.status == StreamStatus.PAUSED

    def register_callback(self, callback: Callable[[StreamEvent], None]) -> None:
        """Register a callback for stream events."""
        self._callbacks.append(callback)

    def _emit(self, event: StreamEvent) -> None:
        """Emit event to all callbacks."""
        for cb in self._callbacks:
            try:
                cb(event)
            except Exception:
                pass

    def _set_status(self, status: StreamStatus) -> None:
        with self._status_lock:
            self._status = status
        self._emit(StreamEvent(type="status", data={"status": status.value}))

    def start_generation(self) -> int:
        """Start a new generation. Returns generation ID."""
        with self._lock:
            self._current_generation_id += 1
            gen_id = self._current_generation_id
            self._stop_requested = False
            self._pause_event.set()
            self._set_status(StreamStatus.STARTING)
        return gen_id

    def set_streaming(self) -> None:
        """Mark as actively streaming."""
        self._set_status(StreamStatus.STREAMING)

    def pause(self) -> bool:
        """Pause generation."""
        if not self.can_pause:
            return False
        self._pause_event.clear()
        self._set_status(StreamStatus.PAUSED)
        self._emit(StreamEvent(type="progress", data={"action": "paused"}))
        return True

    def resume(self) -> bool:
        """Resume generation."""
        if not self.can_resume:
            return False
        self._pause_event.set()
        self._set_status(StreamStatus.STREAMING)
        self._emit(StreamEvent(type="progress", data={"action": "resumed"}))
        return True

    def stop(self) -> bool:
        """Request stop of current generation."""
        if not self.can_stop:
            return False
        self._stop_requested = True
        self._pause_event.set()  # Unblock if paused
        self._set_status(StreamStatus.STOPPED)
        self._emit(StreamEvent(type="progress", data={"action": "stopped"}))
        return True

    def regenerate(self) -> int:
        """Start regeneration (stop current, start new)."""
        self.stop()
        time.sleep(0.1)  # Brief pause
        return self.start_generation()

    def check_stop(self) -> bool:
        """Check if stop was requested. Call frequently during generation."""
        return self._stop_requested

    def wait_if_paused(self) -> None:
        """Block if paused. Call frequently during generation."""
        self._pause_event.wait()

    def complete(self, success: bool = True) -> None:
        """Mark generation as complete."""
        if success:
            self._set_status(StreamStatus.COMPLETED)
            self._emit(StreamEvent(type="done", data={"success": True}))
        else:
            self._set_status(StreamStatus.ERROR)
            self._emit(StreamEvent(type="error", data={"message": "Generation failed"}))
        self._stop_requested = False

    def error(self, message: str) -> None:
        """Mark generation as error."""
        self._set_status(StreamStatus.ERROR)
        self._emit(StreamEvent(type="error", data={"message": message}))
        self._stop_requested = False


class TokenStreamer:
    """
    Stream tokens from a generator with proper UX handling.
    """

    def __init__(self, controller: StreamController):
        self.controller = controller
        self._buffer = ""
        self._token_count = 0

    def stream(
        self,
        generator: Generator[str, None, None],
        generation_id: int,
    ) -> Generator[StreamChunk, None, None]:
        """
        Stream tokens from generator with controller integration.
        """
        self.controller.set_streaming()
        self._token_count = 0
        self._buffer = ""

        try:
            for token in generator:
                # Check for stop/pause
                if self.controller.check_stop():
                    break
                self.controller.wait_if_paused()

                self._token_count += 1
                self._buffer += token

                chunk = StreamChunk(
                    text=token,
                    token_id=self._token_count,
                    metadata={"generation_id": generation_id, "total_tokens": self._token_count},
                )

                self.controller._emit(StreamEvent(
                    type="token",
                    data={"text": token, "token_count": self._token_count},
                ))

                yield chunk

            else:
                # Generator completed normally
                if not self.controller.check_stop():
                    final_chunk = StreamChunk(
                        text="",
                        token_id=self._token_count,
                        is_final=True,
                        metadata={"generation_id": generation_id, "total_tokens": self._token_count},
                    )
                    yield final_chunk
                    self.controller.complete(success=True)
                return

        except Exception as e:
            self.controller.error(str(e))
            raise

        finally:
            # Generator was stopped
            if self.controller.check_stop():
                self.controller.complete(success=False)

    def get_full_text(self) -> str:
        """Get accumulated text."""
        return self._buffer


class StreamingDisplay:
    """
    Console/terminal display for streaming output.
    """

    def __init__(self, controller: StreamController, show_status: bool = True):
        self.controller = controller
        self.show_status = show_status
        self._last_status = ""
        self._start_time = 0
        self._token_count = 0
        controller.register_callback(self._on_event)

    def _on_event(self, event: StreamEvent) -> None:
        if event.type == "status":
            self._last_status = event.data.get("status", "")
            if self.show_status:
                self._print_status()
        elif event.type == "token":
            self._token_count = event.data.get("token_count", 0)
        elif event.type == "progress":
            action = event.data.get("action", "")
            if action:
                print(f"\n[{action.upper()}]", end="", flush=True)
        elif event.type == "done":
            elapsed = time.time() - self._start_time
            print(f"\n[COMPLETED: {self._token_count} tokens in {elapsed:.1f}s]", flush=True)
        elif event.type == "error":
            print(f"\n[ERROR: {event.data.get('message', 'Unknown')}]", flush=True)

    def _print_status(self) -> None:
        if self._last_status:
            print(f"\r[{self._last_status}]", end="", flush=True)

    def start(self) -> None:
        """Call when generation starts."""
        self._start_time = time.time()
        self._token_count = 0
        if self.show_status:
            print("[STARTING...]", end="", flush=True)

    def stop(self) -> None:
        """Call when generation ends."""
        if self.show_status:
            print("", flush=True)  # New line


class StreamingManager:
    """
    High-level manager for streaming generations with full UX control.
    """

    def __init__(self):
        self.controller = StreamController()
        self.streamer = TokenStreamer(self.controller)
        self.display = StreamingDisplay(self.controller)
        self._history: List[Dict[str, Any]] = []
        self._current_generation: Optional[Dict[str, Any]] = None

    def generate(
        self,
        generator_func: Callable[[], Generator[str, None, None]],
        **kwargs,
    ) -> Generator[StreamChunk, None, None]:
        """
        Run a streaming generation with full UX support.

        Args:
            generator_func: Function that returns a token generator
            **kwargs: Additional metadata for history

        Yields:
            StreamChunk objects
        """
        gen_id = self.controller.start_generation()
        self.display.start()

        self._current_generation = {
            "id": gen_id,
            "start_time": time.time(),
            "kwargs": kwargs,
            "chunks": [],
        }

        try:
            generator = generator_func()
            for chunk in self.streamer.stream(generator, gen_id):
                self._current_generation["chunks"].append(chunk)
                yield chunk

        finally:
            self.display.stop()
            if self._current_generation:
                self._current_generation["end_time"] = time.time()
                self._current_generation["full_text"] = self.streamer.get_full_text()
                self._history.append(self._current_generation)
                self._current_generation = None

    def stop(self) -> bool:
        """Stop current generation."""
        return self.controller.stop()

    def pause(self) -> bool:
        """Pause current generation."""
        return self.controller.pause()

    def resume(self) -> bool:
        """Resume current generation."""
        return self.controller.resume()

    def regenerate(self, generator_func: Callable[[], Generator[str, None, None]]) -> Generator[StreamChunk, None, None]:
        """Regenerate last response."""
        # Get last generation kwargs
        last_kwargs = self._history[-1]["kwargs"] if self._history else {}
        return self.generate(generator_func, **last_kwargs)

    def edit_and_resend(
        self,
        edit_index: int,
        new_prompt: str,
        generator_func: Callable[[str], Generator[str, None, None]],
    ) -> Generator[StreamChunk, None, None]:
        """
        Edit a previous prompt and regenerate from that point.

        Args:
            edit_index: Index in history to edit
            new_prompt: New prompt text
            generator_func: Generator function taking prompt
        """
        if edit_index < 0 or edit_index >= len(self._history):
            raise IndexError("Invalid history index")

        # Truncate history after edit point
        self._history = self._history[:edit_index + 1]

        # Generate with new prompt
        return self.generate(lambda: generator_func(new_prompt), prompt=new_prompt)

    def get_history(self) -> List[Dict[str, Any]]:
        """Get generation history."""
        return [
            {
                "id": h["id"],
                "start_time": h["start_time"],
                "end_time": h.get("end_time"),
                "duration": h.get("end_time", 0) - h["start_time"],
                "token_count": len(h["chunks"]),
                "full_text": h.get("full_text", ""),
                "kwargs": h["kwargs"],
            }
            for h in self._history
        ]

    def clear_history(self) -> None:
        """Clear generation history."""
        self._history.clear()

    @property
    def status(self) -> StreamStatus:
        return self.controller.status

    @property
    def is_busy(self) -> bool:
        return self.controller.is_streaming


# Decorator for easy streaming integration
def streaming_generator(manager: StreamingManager):
    """Decorator to make a function streamable."""
    def decorator(func: Callable[..., Generator[str, None, None]]):
        def wrapper(*args, **kwargs):
            def gen():
                return func(*args, **kwargs)
            return manager.generate(gen, args=args, kwargs=kwargs)
        return wrapper
    return decorator