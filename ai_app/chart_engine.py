"""Deterministic programmatic chart generation (bar, line, pie, scatter, histogram, financial, interactive HTML)."""
from __future__ import annotations

import html as html_lib
import json
import re
from pathlib import Path
from typing import Any

_CHART_TYPE_RE = re.compile(
    r"\b(?:(bar|column|line|pie|donut|scatter|histogram|financial|candlestick|area|interactive)\s+(?:chart|plot|graph|visuali[sz]ation)|"
    r"(histogram|scatter\s*plot|bar\s*chart|line\s*chart|pie\s*chart|financial\s*chart))\b",
    re.IGNORECASE,
)


def detect_chart_request(prompt: str) -> str | None:
    """Return normalized chart type if prompt requests a data-driven chart, else None."""
    text = (prompt or "").strip()
    if not text:
        return None
    if re.search(r"\b(?:how\s+to|explain|what\s+is|difference\s+between)\b", text, re.IGNORECASE):
        return None
    if re.search(r"\b(?:pdf|docx|word|xlsx|excel|pptx|powerpoint|csv)\b", text, re.IGNORECASE) and not re.search(
        r"\b(?:chart|plot|histogram|scatter|pie|bar|line)\b", text, re.IGNORECASE
    ):
        return None
    m = _CHART_TYPE_RE.search(text)
    if not m:
        return None
    raw = (m.group(1) or m.group(2) or "bar").lower()
    if "interactive" in text.lower() or "html" in text.lower():
        return "interactive"
    if "pie" in raw or "donut" in raw:
        return "pie"
    if "line" in raw or "area" in raw:
        return "line"
    if "scatter" in raw:
        return "scatter"
    if "hist" in raw:
        return "histogram"
    if "financ" in raw or "candle" in raw:
        return "financial"
    return "bar"


def parse_inline_chart_spec(prompt: str, chart_type: str) -> dict[str, Any] | None:
    """Deterministically extract exact labels, values, and units from inline prompt data."""
    # Match pairs like Q1=120, Q2=150 or Jan: 45.5, Feb: 60 or "North $120k"
    pairs = re.findall(
        r"\b([\w./-]+)\s*[:=]\s*([$\u20ac\u00a3\u20b9]?)\s*"
        r"(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)([%kKmMbB]?)(?!\w|,\d|\.\d)", prompt
    )
    if len(pairs) >= 2:
        currencies = {cur for _, cur, _, _ in pairs if cur}
        percentages = [suffix == "%" for _, _, _, suffix in pairs]
        if len(currencies) > 1 or (any(percentages) and (currencies or not all(percentages))):
            raise ValueError("Please use the same unit for all chart values.")
        unit = next(iter(currencies), "%" if all(percentages) else "")
        scales = {"k": 1000, "m": 1000000, "b": 1000000000}
        values = [float(n.replace(",", "")) * scales.get(s.lower(), 1) for _, _, n, s in pairs]
        return {
            "title": "Data Visualization", "chart_type": chart_type,
            "labels": [pair[0] for pair in pairs],
            "series": [{"name": "Value", "values": values}],
            "x_label": "Category", "y_label": f"Value ({unit})" if unit else "Value",
            "unit": unit,
        }

    # Match raw number list for histogram (e.g. "histogram of 12, 15, 15, 18, 22, 25, 30")
    if chart_type == "histogram":
        nums = [float(x) for x in re.findall(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])", prompt)]
        if len(nums) >= 4:
            return {
                "title": "Distribution Histogram",
                "chart_type": "histogram",
                "labels": [],
                "series": [{"name": "Frequency", "values": nums}],
                "x_label": "Value",
                "y_label": "Frequency",
                "unit": "",
            }
    return None


def build_chart_spec(prompt: str, chart_type: str, engine: Any = None) -> dict[str, Any]:
    """Build a verified chart specification from inline data or bounded LLM JSON extraction."""
    spec = parse_inline_chart_spec(prompt, chart_type)
    if spec:
        return spec

    if engine is not None:
        sys_msg = (
            "Extract only supplied data. Never invent values. Return {} if missing. Produce a clean JSON chart specification for the user's request. "
            "Output ONLY valid JSON with keys: "
            '{"title": str, "chart_type": "bar"|"line"|"pie"|"scatter"|"histogram"|"financial", '
            '"x_label": str, "y_label": str, "unit": str, "labels": [str], '
            '"series": [{"name": str, "values": [number]}]}.'
        )
        try:
            res = engine.chat([{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}], max_tokens=450, temperature=0.1)
            raw = res.get("text", "") if isinstance(res, dict) else str(res)
            m = re.search(r"\{[\s\S]*\}", raw)
            if m:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict) and parsed.get("series"):
                    parsed.setdefault("chart_type", chart_type)
                    return parsed
        except Exception:
            pass

    raise ValueError("Please provide chart labels and numeric values.")


def render_chart_png(spec: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Render a deterministic matplotlib PNG chart preserving exact values, labels, legends, and units."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ctype = str(spec.get("chart_type") or "bar").lower()
    title = str(spec.get("title") or "Chart")
    labels = [str(x) for x in (spec.get("labels") or [])]
    series = [s for s in (spec.get("series") or []) if isinstance(s, dict) and s.get("values")]
    if not series:
        raise ValueError("Missing chart values.")
    unit = str(spec.get("unit") or "")

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    palette = ["#2563EB", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]

    if ctype == "pie":
        vals = [float(v) for v in series[0]["values"]]
        if min(vals) < 0 or not any(vals):
            plt.close(fig)
            raise ValueError("Pie charts require nonnegative values with a positive total.")
        lbls = labels[: len(vals)] or [f"Item {i + 1}" for i in range(len(vals))]
        ax.pie(vals, labels=lbls, autopct="%1.1f%%", startangle=140, colors=palette[: len(vals)])
        ax.axis("equal")
    elif ctype == "histogram":
        vals = [float(v) for v in series[0]["values"]]
        ax.hist(vals, bins=min(10, max(4, len(vals) // 2)), color=palette[0], edgecolor="white", alpha=0.9)
        ax.set_xlabel(str(spec.get("x_label") or "Value"))
        ax.set_ylabel(str(spec.get("y_label") or "Frequency"))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    elif ctype == "scatter":
        for idx, s in enumerate(series):
            vals = [float(v) for v in s["values"]]
            xs = list(range(1, len(vals) + 1))
            ax.scatter(xs, vals, label=str(s.get("name") or f"Series {idx + 1}"), color=palette[idx % len(palette)], s=65)
        if labels:
            ax.set_xticks(range(1, len(labels) + 1))
            ax.set_xticklabels(labels)
        ax.set_xlabel(str(spec.get("x_label") or "X"))
        ax.set_ylabel(str(spec.get("y_label") or "Y"))
        ax.grid(True, linestyle="--", alpha=0.35)
        if len(series) > 1 or series[0].get("name"):
            ax.legend()
    elif ctype in ("line", "financial"):
        for idx, s in enumerate(series):
            vals = [float(v) for v in s["values"]]
            xs = labels[: len(vals)] if len(labels) >= len(vals) else list(range(1, len(vals) + 1))
            ax.plot(xs, vals, marker="o", linewidth=2.2, label=str(s.get("name") or f"Series {idx + 1}"), color=palette[idx % len(palette)])
            if ctype == "financial" and idx == 0:
                ax.fill_between(range(len(xs)), vals, min(vals), color=palette[0], alpha=0.12)
            for xi, v in enumerate(vals):
                ax.annotate(f"{unit}{v:g}" if unit in ("$", "€", "£", "₹") else f"{v:g}{unit}", (xi, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
        ax.set_xlabel(str(spec.get("x_label") or "Period"))
        ax.set_ylabel(str(spec.get("y_label") or "Value"))
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()
    else:
        n_series = len(series)
        n_cats = max(len(s["values"]) for s in series)
        cats = labels[:n_cats] if len(labels) >= n_cats else [f"Item {i + 1}" for i in range(n_cats)]
        width = 0.72 / max(1, n_series)
        x_base = list(range(n_cats))
        for idx, s in enumerate(series):
            vals = [float(v) for v in s["values"]]
            offsets = [x + (idx - (n_series - 1) / 2) * width for x in x_base[: len(vals)]]
            bars = ax.bar(offsets, vals, width=width * 0.92, label=str(s.get("name") or f"Series {idx + 1}"), color=palette[idx % len(palette)])
            for bar, v in zip(bars, vals):
                lbl_txt = f"{unit}{v:g}" if unit in ("$", "€", "£", "₹") else f"{v:g}{unit}"
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), lbl_txt, ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x_base)
        ax.set_xticklabels(cats)
        ax.set_xlabel(str(spec.get("x_label") or "Category"))
        ax.set_ylabel(str(spec.get("y_label") or "Value"))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if n_series > 1 or series[0].get("name"):
            ax.legend()

    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(str(out_path), format="png", dpi=150)
    plt.close(fig)
    return {"file_size": out_path.stat().st_size, "format": "png", "mime_type": "image/png"}


def render_interactive_chart_html(spec: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Render a self-contained interactive HTML/SVG chart with hover tooltips."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    title = html_lib.escape(str(spec.get("title") or "Interactive Chart"))
    if not spec.get("series") or not spec["series"][0].get("values"):
        raise ValueError("Missing chart values.")
    spec_json = json.dumps(spec, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>body{{margin:0;padding:24px;font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0}}
.card{{max-width:780px;margin:0 auto;background:#1e293b;border:1px solid #334155;border-radius:12px;padding:20px}}
h2{{margin:0 0 14px;font-size:18px}}svg{{width:100%;height:340px;display:block}}
.tip{{margin-top:10px;font-size:13px;color:#94a3b8}}</style></head>
<body><div class="card"><h2>{title}</h2><svg id="chart" viewBox="0 0 720 340"></svg><div id="tip" class="tip">Hover a bar or point to inspect exact values.</div></div>
<script>
const spec = {spec_json};
const svg = document.getElementById("chart");
const tip = document.getElementById("tip");
const vals = spec.series[0].values.map(Number);
const labels = spec.labels?.length ? spec.labels : vals.map((_, i) => "Item " + (i + 1));
const minV = Math.min(...vals, 0), maxV = Math.max(...vals, 0);
const padL = 52, padB = 36, padT = 20, w = 720 - padL - 20, h = 340 - padT - padB;
const bw = w / Math.max(vals.length, 1);
vals.forEach((v, i) => {{
  const scale = h / (maxV - minV || 1);
  const bh = Math.abs(v) * scale;
  const x = padL + i * bw + bw * 0.18;
  const y = padT + (maxV - Math.max(v, 0)) * scale;
  const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  rect.setAttribute("x", x); rect.setAttribute("y", y);
  rect.setAttribute("width", bw * 0.64); rect.setAttribute("height", bh);
  rect.setAttribute("rx", "4"); rect.setAttribute("fill", "#3b82f6");
  rect.addEventListener("mouseenter", () => {{ tip.textContent = labels[i] + ": " + v + (spec.unit || ""); }});
  svg.appendChild(rect);
  const tx = document.createElementNS("http://www.w3.org/2000/svg", "text");
  tx.setAttribute("x", x + bw * 0.64 / 2); tx.setAttribute("y", 340 - 12);
  tx.setAttribute("text-anchor", "middle"); tx.setAttribute("fill", "#cbd5e1"); tx.setAttribute("font-size", "12");
  tx.textContent = labels[i] || "";
  svg.appendChild(tx);
}});
</script></body></html>"""
    out_path.write_text(doc, encoding="utf-8")
    return {"file_size": out_path.stat().st_size, "format": "html", "mime_type": "text/html"}
