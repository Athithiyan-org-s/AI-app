"""Scope only local ThinkFrame requests, never model or remote requests."""
import os
from urllib.parse import urlsplit


def authorize_evaluation(request):
    target = urlsplit(request.full_url)
    if (target.scheme != "http" or target.netloc != "127.0.0.1:8000"
            or target.path not in ("/api/chat", "/api/chats")):
        raise ValueError("Evaluation requires the local ThinkFrame API.")
    key = os.getenv("THINKFRAME_EVAL_TOKEN", "")
    if len(key) < 32:
        raise RuntimeError("Configure THINKFRAME_EVAL_TOKEN in the server and evaluation process.")
    request.add_unredirected_header("X-ThinkFrame-Evaluation", key)
