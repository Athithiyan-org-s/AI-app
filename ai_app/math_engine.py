"""Deterministic mathematical and computational engine (SymPy, Decimal, NumPy, Unit & Equation Solver)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+)?(?:calculate|compute|evaluate|solve|what\s+is|what's|find|simplify|factor|differentiate|integrate)\s+",
    re.IGNORECASE,
)
_SUFFIX_RE = re.compile(
    r"\s*(?:reply\s+with\s+(?:just\s+)?(?:the\s+)?(?:final\s+)?number\.?|give\s+(?:the\s+)?final\s+number\.?)\s*$",
    re.IGNORECASE,
)

# Common unit conversion factors to SI base
_UNIT_FACTORS: dict[str, tuple[str, float]] = {
    "km": ("length", 1000.0), "kilometer": ("length", 1000.0), "kilometers": ("length", 1000.0),
    "m": ("length", 1.0), "meter": ("length", 1.0), "meters": ("length", 1.0),
    "cm": ("length", 0.01), "centimeter": ("length", 0.01), "centimeters": ("length", 0.01),
    "mm": ("length", 0.001), "millimeter": ("length", 0.001), "millimeters": ("length", 0.001),
    "mi": ("length", 1609.344), "mile": ("length", 1609.344), "miles": ("length", 1609.344),
    "ft": ("length", 0.3048), "foot": ("length", 0.3048), "feet": ("length", 0.3048),
    "in": ("length", 0.0254), "inch": ("length", 0.0254), "inches": ("length", 0.0254),
    "kg": ("mass", 1000.0), "kilogram": ("mass", 1000.0), "kilograms": ("mass", 1000.0),
    "g": ("mass", 1.0), "gram": ("mass", 1.0), "grams": ("mass", 1.0),
    "lb": ("mass", 453.59237), "lbs": ("mass", 453.59237), "pound": ("mass", 453.59237), "pounds": ("mass", 453.59237),
    "hr": ("time", 3600.0), "hrs": ("time", 3600.0), "hour": ("time", 3600.0), "hours": ("time", 3600.0),
    "min": ("time", 60.0), "mins": ("time", 60.0), "minute": ("time", 60.0), "minutes": ("time", 60.0),
    "s": ("time", 1.0), "sec": ("time", 1.0), "second": ("time", 1.0), "seconds": ("time", 1.0),
    "km/h": ("speed", 1000.0 / 3600.0), "kph": ("speed", 1000.0 / 3600.0),
    "m/s": ("speed", 1.0),
    "mph": ("speed", 1609.344 / 3600.0),
}


def _try_unit_conversion(raw: str) -> dict[str, Any] | None:
    m = re.search(
        r"\bconvert\s+([-+]?\d+(?:\.\d+)?)\s*([a-zA-Z/]+)\s+(?:to|into|in)\s+([a-zA-Z/]+)\b",
        raw,
        re.IGNORECASE,
    )
    if not m:
        return None
    val = float(m.group(1))
    src = m.group(2).lower()
    dst = m.group(3).lower()
    if src in _UNIT_FACTORS and dst in _UNIT_FACTORS:
        dim_s, fac_s = _UNIT_FACTORS[src]
        dim_d, fac_d = _UNIT_FACTORS[dst]
        if dim_s != dim_d:
            return {"ok": False, "error": f"Incompatible units: {src} ({dim_s}) vs {dst} ({dim_d})."}
        out = round(val * fac_s / fac_d, 10)
        out_str = str(int(out)) if out == int(out) else f"{out:.6f}".rstrip("0").rstrip(".")
        return {"ok": True, "result": out_str, "exact": f"{out_str} {dst}", "unit": dst, "kind": "unit_conversion"}
    return None


def _try_word_problem_math(raw: str) -> dict[str, Any] | None:
    """Deterministic solvers for common structured math word problems (compound interest, averages, percentages, equations)."""
    low = raw.lower()

    # 1. Compound interest: principal P, rate r%, time t years
    if "compound interest" in low or ("compounded" in low and "%" in low):
        mp = re.search(r"(?:principal|invest(?:ed|s)?|deposit(?:ed|s)?|\$|rs\.?|inr)\s*\$?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
        mr = re.search(r"(\d+(?:\.\d+)?)\s*%", low)
        mt = re.search(r"(\d+(?:\.\d+)?)\s*years?", low)
        if mp and mr and mt:
            p = float(mp.group(1).replace(",", ""))
            r = float(mr.group(1)) / 100.0
            t = float(mt.group(1))
            n = 12.0 if "monthly" in low else (4.0 if "quarterly" in low else (2.0 if "semi-annual" in low or "half-yearly" in low else 1.0))
            amount = p * ((1.0 + r / n) ** (n * t))
            ci = amount - p
            return {
                "ok": True,
                "result": f"{amount:.2f}",
                "exact": f"final_amount={amount:.2f}, compound_interest={ci:.2f}",
                "kind": "compound_interest",
            }

    # 2. Average / mean of a list of numbers
    m_avg = re.search(r"\b(?:average|mean)\s+of\s+([-\d.,\s]+(?:and\s+[-\d.]+)?)", low)
    if m_avg:
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m_avg.group(1))]
        if len(nums) >= 2:
            avg = sum(nums) / len(nums)
            out_str = str(int(avg)) if avg == int(avg) else f"{avg:.6f}".rstrip("0").rstrip(".")
            return {"ok": True, "result": out_str, "exact": f"sum={sum(nums)}, count={len(nums)}, mean={out_str}", "kind": "mean"}

    # 3. Percentage change: from A to B
    m_pct = re.search(r"percentage\s+(?:increase|decrease|change)\s+from\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)", low)
    if m_pct:
        a, b = float(m_pct.group(1)), float(m_pct.group(2))
        if a != 0:
            pct = ((b - a) / abs(a)) * 100.0
            out_str = str(int(pct)) if pct == int(pct) else f"{pct:.4f}".rstrip("0").rstrip(".")
            return {"ok": True, "result": f"{out_str}%", "exact": f"{out_str}%", "kind": "percentage_change"}

    return None


def _normalize_nl_math(raw: str) -> str:
    s = _SUFFIX_RE.sub("", (raw or "").strip())
    s = re.sub(r"\s*\((?:v|case|trial)\s*\d+\)\s*$", "", s, flags=re.IGNORECASE)
    s = _SUFFIX_RE.sub("", s).strip()
    s = _PREFIX_RE.sub("", s).rstrip("?.").strip()
    m_prime = re.match(r"^(?:is\s+)?(\d+)\s+(?:a\s+)?prime(?:\s+number)?$", s, re.IGNORECASE)
    if m_prime:
        return f"isprime({m_prime.group(1)})"
    s = re.sub(r"\b(?:the\s+)?square\s+root\s+of\s+([0-9.]+)", r"sqrt(\1)", s, flags=re.IGNORECASE)
    s = re.sub(r"([0-9.]+)\s*%\s*of\s*([0-9.]+)", r"(\1/100)*(\2)", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+)!", r"factorial(\1)", s)
    s = s.replace("×", "*").replace("÷", "/").replace("^", "**")
    return s.strip()


def _extract_equation(raw: str) -> str | None:
    """Extract an algebraic equation like '2x + 5 = 17' or 'x^2 - 5x + 6 = 0'."""
    cleaned = re.sub(r"\b(?:solve|equation|for\s+[a-zA-Z])\b", " ", raw or "", flags=re.IGNORECASE)
    m = re.search(r"([0-9a-zA-Z.+\-*/^()\s]+=\s*[0-9a-zA-Z.+\-*/^()\s]+)", cleaned)
    if not m:
        return None
    eq = m.group(1).strip()
    if any(ch.isalpha() for ch in eq) and "=" in eq:
        # Insert implicit multiplication e.g. 2x -> 2*x
        eq = re.sub(r"(\d)([a-zA-Z])", r"\1*\2", eq)
        eq = eq.replace("^", "**")
        return eq
    return None


def evaluate_math(expression_or_code: str, timeout: int = 10) -> dict[str, Any]:
    """Execute deterministic Python math/data computation in an isolated subprocess."""
    raw = (expression_or_code or "").strip()
    if not raw:
        return {"ok": False, "error": "Empty expression."}

    unit_res = _try_unit_conversion(raw)
    if unit_res is not None:
        return unit_res

    wp_res = _try_word_problem_math(raw)
    if wp_res is not None:
        return wp_res

    eq_str = _extract_equation(raw)
    code = _normalize_nl_math(raw)
    if not code and not eq_str:
        return {"ok": False, "error": "Empty expression."}

    # Block dangerous imports/builtins in expression/script
    forbidden = ("os.system", "subprocess", "socket", "shutil", "open(", "__import__", "eval(", "exec(", "urllib", "httpx")
    lower = (code + " " + (eq_str or "")).lower()
    for bad in forbidden:
        if bad in lower:
            return {"ok": False, "error": f"Disallowed operation in math sandbox: {bad}"}

    runner = f"""
import json, math, decimal
from decimal import Decimal
import sympy as sp

result_obj = {{"ok": True, "result": None, "latex": None, "stdout": ""}}
try:
    eq_str = {json.dumps(eq_str)}
    if eq_str and "=" in eq_str:
        lhs_s, rhs_s = eq_str.split("=", 1)
        lhs = sp.sympify(lhs_s)
        rhs = sp.sympify(rhs_s)
        syms = sorted(list((lhs - rhs).free_symbols), key=lambda s: s.name)
        if syms:
            sols = sp.solve(sp.Eq(lhs, rhs), syms[0])
            sol_str = ", ".join(str(s) for s in sols) if isinstance(sols, list) else str(sols)
            result_obj["result"] = sol_str
            result_obj["exact"] = f"{{syms[0]}} = {{sol_str}}"
            result_obj["latex"] = sp.latex(sols)
            print(json.dumps(result_obj))
            raise SystemExit(0)

    expr = {json.dumps(code)}
    try:
        parsed = sp.sympify(expr)
        simplified = sp.simplify(parsed)
        numeric = None
        try:
            if simplified.is_number:
                numeric = str(sp.N(simplified, 15))
        except Exception:
            pass
        result_obj["result"] = numeric if numeric is not None else str(simplified)
        result_obj["exact"] = str(simplified)
        result_obj["latex"] = sp.latex(simplified)
    except Exception:
        import numpy as np
        ns = {{"sp": sp, "np": np, "math": math, "Decimal": Decimal}}
        val = eval(compile(expr, "<math>", "eval"), {{"__builtins__": {{"abs": abs, "min": min, "max": max, "sum": sum, "len": len, "round": round, "range": range}}}}, ns)
        result_obj["result"] = str(val)
except SystemExit:
    pass
except Exception as exc:
    result_obj = {{"ok": False, "error": str(exc)}}
print(json.dumps(result_obj))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(runner)
        tmp_path = Path(f.name)

    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0:
            return {"ok": False, "error": proc.stderr.strip() or "Math execution failed."}
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "Math evaluation timed out."}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        tmp_path.unlink(missing_ok=True)
