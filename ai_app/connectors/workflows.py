"""Cross-application autonomous workflows (Figma->GitHub, GitHub->Vercel, Notion/Drive->Dev)."""
from __future__ import annotations

from typing import Any

from .registry import ConnectorRegistry


class CrossAppWorkflowEngine:
    def __init__(self, registry: ConnectorRegistry, dev_agent: Any = None, db: Any = None):
        self.registry = registry
        self.dev_agent = dev_agent
        self.db = db
        self._completed_ops: dict[str, dict[str, Any]] = {}

    def _op_done(self, run_id: str, step_key: str) -> dict[str, Any] | None:
        key = f"{run_id}:{step_key}" if run_id else ""
        if not key:
            return None
        if key in self._completed_ops:
            return self._completed_ops[key]
        if self.db is not None:
            try:
                from ..database import Setting
                with self.db.session() as s:
                    row = s.query(Setting).filter(Setting.key == f"wf_op:{key}").first()
                    if row:
                        import json
                        val = json.loads(row.value)
                        self._completed_ops[key] = val
                        return val
            except Exception:
                pass
        return None

    def _record_op(self, run_id: str, step_key: str, res: dict[str, Any]) -> None:
        key = f"{run_id}:{step_key}" if run_id else ""
        if not key or not res.get("ok"):
            return
        self._completed_ops[key] = res
        if self.db is not None:
            try:
                import json
                from ..database import Setting
                with self.db.session() as s:
                    row = s.query(Setting).filter(Setting.key == f"wf_op:{key}").first()
                    payload = json.dumps(res)
                    if row:
                        row.value = payload
                    else:
                        s.add(Setting(key=f"wf_op:{key}", value=payload))
            except Exception:
                pass

    def run_workflow(self, workflow_name: str, params: dict[str, Any], *, authorized: bool = False) -> dict[str, Any]:
        wf = (workflow_name or "").strip().lower()
        run_id = str(params.get("run_id") or "")
        steps: list[dict[str, Any]] = []

        if wf == "figma_to_github":
            figma = self.registry.get("figma")
            gh = self.registry.get("github")
            if not figma or not gh:
                return {"ok": False, "error": "Figma or GitHub connector unavailable."}
            f_res = self.registry.executor.execute(figma, "inspect_file", {"file_key": params.get("figma_key", "")})
            steps.append({"step": "inspect_figma", "result": f_res})
            g_res = self.registry.executor.execute(gh, "list_branches", {"repo": params.get("repo", "")})
            steps.append({"step": "inspect_github", "result": g_res})
            return {"ok": bool(f_res.get("ok") or g_res.get("ok")), "workflow": wf, "steps": steps}

        if wf == "github_to_vercel":
            gh = self.registry.get("github")
            vc = self.registry.get("vercel")
            if not gh or not vc:
                return {"ok": False, "error": "GitHub or Vercel connector unavailable."}
            d_res = self.registry.executor.execute(vc, "list_deployments", {"project_id": params.get("project_id", ""), "limit": 5})
            steps.append({"step": "inspect_vercel_deployments", "result": d_res})
            r_res = self.registry.executor.execute(gh, "list_actions", {"repo": params.get("repo", "")})
            steps.append({"step": "inspect_github_actions", "result": r_res})
            if params.get("redeploy_preview") and params.get("deployment_id"):
                cached = self._op_done(run_id, "redeploy_preview")
                if cached is not None:
                    p_res = {**cached, "deduplicated": True}
                else:
                    p_res = self.registry.executor.execute(
                        vc,
                        "redeploy_preview",
                        {"deployment_id": params["deployment_id"], "name": params.get("project_name", "")},
                        authorized=authorized,
                    )
                    self._record_op(run_id, "redeploy_preview", p_res)
                steps.append({"step": "redeploy_preview", "result": p_res})
            return {"ok": True, "workflow": wf, "steps": steps}

        if wf == "notion_to_development":
            notion = self.registry.get("notion")
            repo_prov = self.registry.get(params.get("repo_provider", "github"))
            if not notion or not repo_prov:
                return {"ok": False, "error": "Notion or repository connector unavailable."}
            n_res = self.registry.executor.execute(notion, "read_page_blocks", {"page_id": params.get("page_id", "")})
            steps.append({"step": "read_notion_requirements", "result": n_res})
            r_res = self.registry.executor.execute(repo_prov, "list_issues", {"repo": params.get("repo", "")})
            steps.append({"step": "inspect_repo", "result": r_res})
            return {"ok": True, "workflow": wf, "steps": steps}

        if wf == "gdrive_to_application":
            gd = self.registry.get("google_drive")
            if not gd:
                return {"ok": False, "error": "Google Drive connector unavailable."}
            f_res = self.registry.executor.execute(gd, "read_file", {"file_id": params.get("file_id", ""), "mime_type": params.get("mime_type", "")})
            steps.append({"step": "read_drive_requirements", "result": f_res})
            return {"ok": bool(f_res.get("ok")), "workflow": wf, "steps": steps}

        if wf == "complete_product_development":
            for sub in ("gdrive_to_application", "notion_to_development", "figma_to_github", "github_to_vercel"):
                if params.get(sub, True):
                    steps.append({"subworkflow": sub, "result": self.run_workflow(sub, params, authorized=authorized)})
            return {"ok": True, "workflow": wf, "steps": steps}

        return {"ok": False, "error": f"Unknown workflow: {workflow_name}"}
