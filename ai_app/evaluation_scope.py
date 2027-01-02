"""Capability for explicitly scoped evaluation requests on the owner API."""
from contextvars import ContextVar
import os
import secrets

from fastapi import HTTPException
from starlette.datastructures import Headers

_authorized = ContextVar("evaluation_authorized", default=False)


def evaluation_active():
    return _authorized.get()


def require_evaluator():
    if not evaluation_active():
        raise HTTPException(403, "Evaluation access required.")


class EvaluationScope:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        expected = os.getenv("THINKFRAME_EVAL_TOKEN", "")
        supplied = Headers(scope=scope).getlist("x-thinkframe-evaluation")
        granted = (len(expected) >= 32 and len(supplied) == 1
                   and secrets.compare_digest(expected.encode(), supplied[0].encode()))
        marker = _authorized.set(granted)
        try:
            await self.app(scope, receive, send)
        finally:
            _authorized.reset(marker)
