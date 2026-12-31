"""Autonomous software engineering agent & persistent multi-agent orchestrator."""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from typing import Any, Iterator

from .database import AgentTask, DatabaseManager, TaskCheckpoint, utc_now
from .inference import LlamaCppEngine
from .router import classify_request
from .tools import ToolRegistry

PHASES = [
    "understand_request",
    "inspect_repository",
    "plan_implementation",
    "implement_changes",
    "verify_and_test",
    "completed",
]

_TOOL_CALL_RE = re.compile(r"```(?:tool|json)\s*\n(\{.*?\})\s*\n```", re.DOTALL)


class AutonomousDevAgent:
    def __init__(self, db: DatabaseManager, engine: LlamaCppEngine, tools: ToolRegistry):
        self.db = db
        self.engine = engine
        self.tools = tools
        self._cancel_flags: dict[str, threading.Event] = {}
        self._pause_flags: dict[str, threading.Event] = {}

    def create_task(self, title: str, goal: str, chat_id: str | None = None, project_id: str | None = None) -> dict[str, Any]:
        task_id = uuid.uuid4().hex
        checklist = [{"phase": p, "status": "pending"} for p in PHASES]
        with self.db.session() as sess:
            sess.add(AgentTask(
                id=task_id,
                chat_id=chat_id,
                project_id=project_id,
                title=title[:250],
                goal=goal,
                status="pending",
                current_phase="understand_request",
                checklist_json=json.dumps(checklist),
            ))
        return self.get_task(task_id) or {"id": task_id}

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self.db.session() as sess:
            t = sess.get(AgentTask, task_id)
            if not t:
                return None
            cps = (
                sess.query(TaskCheckpoint)
                .filter(TaskCheckpoint.task_id == task_id)
                .order_by(TaskCheckpoint.id.desc())
                .limit(10)
                .all()
            )
            return {
                "id": t.id,
                "chat_id": t.chat_id,
                "project_id": t.project_id,
                "title": t.title,
                "goal": t.goal,
                "status": t.status,
                "current_phase": t.current_phase,
                "checklist": json.loads(t.checklist_json or "[]"),
                "result_summary": t.result_summary,
                "error_message": t.error_message,
                "created_at": t.created_at,
                "updated_at": t.updated_at,
                "checkpoints": [
                    {"id": c.id, "step_name": c.step_name, "state": json.loads(c.state_json or "{}"), "created_at": c.created_at}
                    for c in cps
                ],
            }

    def list_tasks(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.db.session() as sess:
            rows = sess.query(AgentTask).order_by(AgentTask.updated_at.desc()).limit(limit).all()
            return [
                {
                    "id": r.id,
                    "title": r.title,
                    "status": r.status,
                    "current_phase": r.current_phase,
                    "updated_at": r.updated_at,
                }
                for r in rows
            ]

    def pause_task(self, task_id: str) -> None:
        ev = self._pause_flags.setdefault(task_id, threading.Event())
        ev.set()
        with self.db.session() as sess:
            t = sess.get(AgentTask, task_id)
            if t and t.status in ("pending", "running"):
                t.status = "paused"
                t.updated_at = utc_now()

    def cancel_task(self, task_id: str) -> None:
        ev = self._cancel_flags.setdefault(task_id, threading.Event())
        ev.set()
        with self.db.session() as sess:
            t = sess.get(AgentTask, task_id)
            if t:
                t.status = "cancelled"
                t.updated_at = utc_now()

    def cancel_all_active(self) -> None:
        for ev in list(self._cancel_flags.values()):
            ev.set()

    def resume_task(self, task_id: str) -> dict[str, Any] | None:
        """Load latest checkpoint and mark a paused/interrupted task ready for continuation."""
        with self.db.session() as sess:
            t = sess.get(AgentTask, task_id)
            if not t:
                return None
            if t.status in ("paused", "failed"):
                t.status = "pending"
                t.updated_at = utc_now()
        return self.get_task(task_id)

    def start_task_background(self, task_id: str, max_steps: int = 8, allow_write: bool = False) -> dict[str, Any]:
        """Run an AgentTask asynchronously in a background daemon thread with checkpoints."""
        t_info = self.get_task(task_id)
        if not t_info:
            raise ValueError(f"Task not found: {task_id}")

        with self.db.session() as sess:
            claimed = sess.query(AgentTask).filter(AgentTask.id == task_id, AgentTask.status == "pending").update({"status": "running"})
            if not claimed:
                return {"started": False, "task_id": task_id}

        def _worker() -> None:
            try:
                for _ in self.run_agent_turn(t_info["goal"], task_id=task_id, max_steps=max_steps, allow_write=allow_write):
                    pass
            except Exception as exc:
                with self.db.session() as sess:
                    t = sess.get(AgentTask, task_id)
                    if t:
                        t.status = "failed"
                        t.error_message = str(exc)[:1000]
                        t.updated_at = utc_now()

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "task_id": task_id}

    def recover_interrupted_tasks(self) -> list[str]:
        """Recover tasks left in 'running' state after an unexpected restart."""
        recovered: list[str] = []
        with self.db.session() as sess:
            rows = sess.query(AgentTask).filter(AgentTask.status == "running").all()
            for r in rows:
                r.status = "paused"
                r.updated_at = utc_now()
                recovered.append(r.id)
        return recovered

    @staticmethod
    def compress_history(messages: list[dict[str, Any]], max_recent: int = 8) -> list[dict[str, Any]]:
        """Compress older conversation turns into a concise summary to preserve context budget."""
        if len(messages) <= max_recent:
            return messages
        older = messages[:-max_recent]
        recent = messages[-max_recent:]
        summary_lines = []
        for m in older:
            role = m.get("role", "user")
            snippet = str(m.get("content", "")).replace("\n", " ")[:140]
            summary_lines.append(f"- {role}: {snippet}")
        compressed = {
            "role": "system",
            "content": "Earlier conversation summary:\n" + "\n".join(summary_lines[-8:]),
        }
        return [compressed] + recent

    def _checkpoint(self, task_id: str, step_name: str, phase: str, state: dict[str, Any]) -> None:
        with self.db.session() as sess:
            t = sess.get(AgentTask, task_id)
            if t:
                t.current_phase = phase
                t.updated_at = utc_now()
            sess.add(TaskCheckpoint(
                task_id=task_id,
                step_name=step_name,
                state_json=json.dumps(state, ensure_ascii=False),
            ))

    def run_agent_turn(
        self,
        goal: str,
        *,
        task_id: str | None = None,
        max_steps: int = 6,
        allow_write: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Execute a structured ReAct/tool-calling autonomous development turn."""
        if not task_id:
            created = self.create_task(goal[:80], goal)
            task_id = created["id"]

        cancel_ev = self._cancel_flags.setdefault(task_id, threading.Event())
        pause_ev = self._pause_flags.setdefault(task_id, threading.Event())
        cancel_ev.clear()
        pause_ev.clear()

        with self.db.session() as sess:
            t = sess.get(AgentTask, task_id)
            if t:
                t.status = "running"
                t.updated_at = utc_now()

        yield {"type": "status", "text": "Analyzing repository & requirements"}
        self.tools.snapshot_protected_tests()
        self.tools.code_index.index_repository(incremental=True)
        route = classify_request(goal, has_repo=True)
        self._checkpoint(task_id, "route_classified", "inspect_repository", route.to_dict())

        dev_tool_names = {"list_files", "read_file", "search_code", "find_symbol", "create_file", "apply_patch", "run_tests", "inspect_git_status", "inspect_git_diff", "analyze_ci_failure"}
        if any(p in goal.lower() for p in ("github", "google drive", "drive", "figma", "vercel", "gitlab", "notion", "connector", "workflow")):
            dev_tool_names.update({"connector_execute", "connector_workflow"})
        if not allow_write:
            dev_tool_names -= {"create_file", "apply_patch", "run_tests", "connector_execute", "connector_workflow"}
        schemas = [s for s in self.tools.list_schemas() if s["name"] in dev_tool_names]
        _required_map = {
            "list_files": [],
            "read_file": ["path"],
            "search_code": ["query"],
            "find_symbol": ["name"],
            "create_file": ["path", "content"],
            "apply_patch": ["path", "target", "replacement"],
            "run_tests": ["framework"],
            "analyze_ci_failure": ["log_text"],
            "connector_execute": ["provider", "action"],
            "connector_workflow": ["workflow"],
        }
        _type_map = {"int": "integer", "boolean": "boolean", "object": "object"}
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": s["name"],
                    "description": s["description"],
                    "parameters": {
                        "type": "object",
                        "properties": {k: {"type": _type_map.get(v, "string")} for k, v in s.get("parameters", {}).items()},
                        "required": _required_map.get(s["name"], list(s.get("parameters", {}).keys())),
                    },
                },
            }
            for s in schemas
        ]
        system_prompt = (
            "You are ThinkFrame AI, an autonomous local software engineering assistant.\n"
            "Always use the provided tools (`create_file`, `apply_patch`, `read_file`, `run_tests`) to inspect, write, and test real files.\n"
            "Do not just output code in text — call `create_file` for each file and `run_tests` to verify. Do not overwrite existing test files unless asked."
        )
        if not allow_write:
            system_prompt = "Inspect using read-only tools. Explain proposed changes. Do not claim files changed or commands ran."
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": goal},
        ]

        final_answer = ""
        action_required = any(k in goal.lower() for k in ("create_file", "apply_patch", "create ", "implement ", "fix ", "build ", "write ", "dashboard", "frontend", "website", "component"))
        did_write_tool = False
        retried_missing_action = False
        next_tool_choice = "auto"
        total_tool_calls = 0
        max_tool_calls = 16
        seen_actions: dict[str, int] = {}
        no_progress_steps = 0
        turn_start = time.monotonic()
        max_duration_s = 120.0
        referenced_files = re.findall(r"[\w./-]+\.(?:py|js|jsx|ts|tsx|html|css|yml|yaml|txt|json|sql)", goal)
        needs_multi_step = len(referenced_files) >= 2 or any(k in goal.lower() for k in ("fix ", "bug", "repair", "run_tests", "analyze_ci_failure", "integration"))
        effective_max_steps = min(14, max(max_steps, 10 if len(referenced_files) >= 3 else (8 if needs_multi_step else max_steps)))

        for step in range(effective_max_steps):
            if cancel_ev.is_set() or self.engine._cancel_event.is_set():
                yield {"type": "cancelled"}
                yield {"type": "status", "text": "Task cancelled"}
                return
            if pause_ev.is_set():
                yield {"type": "status", "text": "Task paused"}
                return
            if (time.monotonic() - turn_start) > max_duration_s:
                yield {"type": "status", "text": "Agent execution budget reached"}
                break

            yield {"type": "status", "text": f"Agent step {step + 1}/{effective_max_steps}"}
            if not self.engine.is_running():
                yield {"type": "error", "message": "Local inference engine is not running."}
                return

            step_text_parts: list[str] = []
            native_calls: list[dict[str, Any]] = []
            step_cancelled = False
            for ev in self.engine.stream_chat(messages, max_tokens=route.max_tokens, temperature=route.temperature, tools=openai_tools, tool_choice=next_tool_choice):
                if ev["type"] == "delta":
                    step_text_parts.append(ev["text"])
                elif ev["type"] == "tool_call":
                    native_calls.append(ev)
                elif ev["type"] == "cancelled":
                    step_cancelled = True
                    yield ev
                    break
                elif ev["type"] == "error":
                    yield ev
                    return
                elif ev["type"] == "stats":
                    yield ev

            if step_cancelled or cancel_ev.is_set():
                return
            next_tool_choice = "auto"

            step_text = "".join(step_text_parts)
            calls: list[tuple[str, dict[str, Any]]] = []
            parse_errors: list[str] = []
            for nc in native_calls:
                try:
                    calls.append((nc["name"], json.loads(nc["arguments"] or "{}")))
                except Exception as exc:
                    parse_errors.append(f"Invalid JSON arguments for {nc['name']}: {exc}")
            if not calls:
                for raw_call in _TOOL_CALL_RE.findall(step_text):
                    try:
                        parsed = json.loads(raw_call)
                        calls.append((str(parsed.get("name", "")), parsed.get("args") or {}))
                    except Exception as exc:
                        parse_errors.append(f"Invalid tool JSON block: {exc}")

            if not calls and parse_errors and step < max_steps - 1:
                messages.append({"role": "assistant", "content": step_text})
                messages.append({"role": "user", "content": "\n".join(parse_errors) + "\nRetry with valid JSON arguments."})
                continue

            if not calls:
                if not step_text.strip():
                    no_progress_steps += 1
                    if no_progress_steps >= 2:
                        break
                # Missing-action detection: if implementation was requested and no write tool ran yet, force tool call on retry
                if action_required and allow_write and not did_write_tool and not retried_missing_action and step < max_steps - 1:
                    retried_missing_action = True
                    next_tool_choice = "required"
                    messages.append({"role": "assistant", "content": step_text})
                    messages.append({
                        "role": "user",
                        "content": "You have not called `create_file` or `apply_patch` yet. Call `create_file` right now with the requested filename and code.",
                    })
                    continue
                final_answer = step_text
                yield {"type": "delta", "text": step_text}
                break

            messages.append({"role": "assistant", "content": step_text or f"Calling tools: {[c[0] for c in calls]}"})
            tool_outputs: list[str] = []
            repeated_loop = False
            for t_name, t_args in calls[:4]:
                if total_tool_calls >= max_tool_calls:
                    repeated_loop = True
                    break
                action_sig = f"{t_name}:{json.dumps(t_args, sort_keys=True, ensure_ascii=False)}"
                seen_actions[action_sig] = seen_actions.get(action_sig, 0) + 1
                if seen_actions[action_sig] > 2:
                    tool_outputs.append(f"Stopped repeated tool call `{t_name}` (called more than twice with identical arguments).")
                    repeated_loop = True
                    break
                total_tool_calls += 1
                try:
                    yield {"type": "status", "text": f"Running tool: {t_name}"}
                    res = self.tools.execute(t_name, t_args, allow_write=allow_write)
                    if t_name in ("create_file", "apply_patch") and res.get("ok"):
                        did_write_tool = True
                    tool_outputs.append(f"Tool `{t_name}` result:\n```json\n{json.dumps(res, ensure_ascii=False)[:3500]}\n```")
                    if t_name == "run_tests" and res.get("ok") is False:
                        tool_outputs.append("Tests FAILED. Inspect the error output above, fix the implementation file (not any protected test file), and re-run `run_tests`.")
                    self._checkpoint(task_id, f"tool:{t_name}", "implement_changes", {"args": t_args, "ok": res.get("ok", True)})
                except Exception as exc:
                    tool_outputs.append(f"Tool exec error: {exc}")

            messages.append({"role": "user", "content": "\n\n".join(tool_outputs)})
            if repeated_loop:
                break

        if not final_answer and not cancel_ev.is_set() and not pause_ev.is_set() and self.engine.is_running():
            yield {"type": "status", "text": "Summarizing verified results"}
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"] += "\n\nProvide a concise final summary based strictly on the tool results above, explicitly naming any failing test, exception type, status codes, or modified files."
            else:
                messages.append({"role": "user", "content": "Provide a concise final summary based strictly on the tool results above, explicitly naming any failing test, exception type, status codes, or modified files."})
            sum_parts: list[str] = []
            for ev in self.engine.stream_chat(messages, max_tokens=route.max_tokens, temperature=0.2):
                if ev["type"] == "delta":
                    sum_parts.append(ev["text"])
                    yield ev
                elif ev["type"] == "stats":
                    yield ev
            final_answer = "".join(sum_parts)

        with self.db.session() as sess:
            t = sess.get(AgentTask, task_id)
            if t:
                t.status = "completed"
                t.current_phase = "completed"
                t.result_summary = final_answer[:2000]
                t.updated_at = utc_now()
        self._checkpoint(task_id, "finished", "completed", {"summary_len": len(final_answer)})
