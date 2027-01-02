"""Request-local recovery decisions. Only replay uncommitted, pure inference."""
import time

from sqlalchemy.exc import InterfaceError, OperationalError, TimeoutError as PoolTimeout


def persist(operation):
    """Caller must open a fresh transaction and reconcile by stable identity."""
    for attempt in range(3):
        try:
            return operation()
        except (OperationalError, InterfaceError, PoolTimeout):
            if attempt == 2:
                raise
            time.sleep(.15 * 2**attempt)


def classify(error):
    if isinstance(error, MemoryError):
        return "memory"
    if isinstance(error, (ConnectionError, TimeoutError)):
        return "transport"
    if isinstance(error, dict):
        return {"stream_interrupted": "transport", "stalled": "transport",
                "context_limit": "context", "empty_response": "empty",
                "out_of_memory": "memory"}.get(error.get("code"))
    text = str(error).lower()
    if "out of memory" in text or "cuda_error_out_of_memory" in text:
        return "memory"
    if "exceeds the available context" in text or "context length" in text:
        return "context"
    if type(error).__module__.startswith("httpx") or "invalid inference stream frame" in text:
        return "transport"
    return None


class Recovery:
    def __init__(self, engine, request_id, deadline=None):
        self.engine = engine
        self.request_id = request_id
        self.deadline = deadline if deadline is not None else time.monotonic() + 300
        self.attempts = 0
        self.offset = -1

    def wait(self, error, offset=None):
        if not classify(error) or self.attempts >= 2:
            return False
        if offset is not None:
            if offset <= self.offset:
                return False
            self.offset = offset
        delay = .15 * 2**self.attempts
        if time.monotonic() + delay >= self.deadline:
            return False
        self.attempts += 1
        for _ in range(round(delay / .05)):
            if self.engine.cancelled(self.request_id):
                raise InterruptedError
            time.sleep(.05)
        if self.engine.cancelled(self.request_id):
            raise InterruptedError
        return time.monotonic() < self.deadline

    def buffered(self, messages, **options):
        """Artifact drafts are private until a complete stream passes validation."""
        while True:
            error = {"code": "stream_interrupted"}
            if self.engine.cancelled(self.request_id):
                raise InterruptedError
            try:
                for event in self.engine.stream_chat(messages, request_id=self.request_id, **options):
                    if event["type"] == "cancelled" or self.engine.cancelled(self.request_id):
                        raise InterruptedError
                    if event["type"] == "error":
                        error = event
                        break
                    if event["type"] == "stats":
                        return
                    yield event
            except InterruptedError:
                raise
            except Exception as exc:
                error = exc
            if not self.wait(error):
                raise RuntimeError("The file could not be completed.")
            yield {"type": "discard_draft"}


def continuation_reason(stats, *, open_block, missing):
    """Interpret one worker pass. No punctuation guessing or resuming a stop request."""
    if stats.get("cancelled") or stats.get("finish_reason") == "cancelled":
        return None
    if open_block:
        return "open_block"
    if missing:
        return "missing_sections"
    if (stats.get("truncated") or stats.get("finish_reason") in ("length", "max_tokens")
            or stats.get("done_reason") == "length"
            or stats.get("termination_reason") == "token_budget_exhausted"):
        return "token_budget_exhausted"
    return None


def manual_continuation_available(status, finish, metadata, content):
    """Only a saved, nonempty terminal prefix can be resumed by the user."""
    if not content.strip() or status in {"queued", "preparing", "generating", "streaming", "recovering"}:
        return False
    if status in {"truncated", "interrupted", "cancelled"} or finish == "length":
        return True
    # Legacy messages predate explicit generation status.
    return bool(not finish and (metadata.get("truncated") or metadata.get("interrupted")
                               or metadata.get("done_reason") == "length"
                               or metadata.get("termination_reason") == "token_budget_exhausted"))
