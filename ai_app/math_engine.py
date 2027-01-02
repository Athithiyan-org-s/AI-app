"""Deterministic mathematical and computational engine (SymPy, Decimal, NumPy, Unit & Equation Solver)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import ast
import time
from decimal import Decimal
from typing import Any

_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+)?(?:calculate|compute|evaluate|solve|what\s+is|what's|find|simplify|factor|differentiate|integrate)\s+",
    re.IGNORECASE,
)
_SUFFIX_RE = re.compile(
    r"(?:[?!,;:.]\s*|\s+)(?=(?:reply|respond|answer|return|give|output|print|show|only|just)\b)(?:(?:reply|respond|answer|return|give|output|print|show)"
    r"(?:\s+with)?\s+)?(?:(?:just|only)\s+)?(?:the\s+)?(?:final\s+)?"
    r"(?:number|numeric(?:al)?\s+(?:answer|result)|answer|result)(?:\s+only)?[.!]?\s*$",
    re.IGNORECASE,
)


def number_only_request(raw: str) -> bool:
    match = _SUFFIX_RE.search(raw)
    return bool(match and re.search(r"\b(?:only|just|number|numeric|numerical)\b", match[0], re.I)
                and re.search(r"\d", raw[:match.start()]))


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
        r"\bconvert\s+([-+]?\d+(?:\.\d+)?)\s*°?\s*([a-zA-Z/]+)\s+(?:to|into|in)\s+°?\s*([a-zA-Z/]+)\b",
        raw,
        re.IGNORECASE,
    )
    if not m:
        return None
    val = Decimal(m.group(1))
    src = m.group(2).lower()
    dst = m.group(3).lower()
    temp_map = {"c": "c", "celsius": "c", "f": "f", "fahrenheit": "f", "k": "k", "kelvin": "k"}
    if src in temp_map and dst in temp_map:
        s_t, d_t = temp_map[src], temp_map[dst]
        if s_t == d_t:
            out = val
        else:
            c_val = val if s_t == "c" else (val - Decimal("32")) * Decimal("5") / Decimal("9") if s_t == "f" else val - Decimal("273.15")
            out = c_val if d_t == "c" else (c_val * Decimal("9") / Decimal("5")) + Decimal("32") if d_t == "f" else c_val + Decimal("273.15")
        out = round(out, 6)
        out_str = str(int(out)) if out == int(out) else f"{out:.4f}".rstrip("0").rstrip(".")
        return {"ok": True, "result": out_str, "exact": f"{out_str} {dst}", "unit": dst, "kind": "unit_conversion"}
    if src in _UNIT_FACTORS and dst in _UNIT_FACTORS:
        dim_s, fac_s = _UNIT_FACTORS[src]
        dim_d, fac_d = _UNIT_FACTORS[dst]
        if dim_s != dim_d:
            return {"ok": False, "error": f"Incompatible units: {src} ({dim_s}) vs {dst} ({dim_d})."}
        out = round(val * Decimal(str(fac_s)) / Decimal(str(fac_d)), 10)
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
            p = Decimal(mp.group(1).replace(",", ""))
            r = Decimal(mr.group(1)) / 100
            t = Decimal(mt.group(1))
            n = 12 if "monthly" in low else 4 if "quarterly" in low else 2 if "semi-annual" in low or "half-yearly" in low else 1
            if n*t > 1200 or r > 100:
                return None
            amount = p * (1 + r/n)**(n*t)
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
        nums = [Decimal(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m_avg.group(1))]
        if len(nums) >= 2:
            avg = sum(nums) / len(nums)
            out_str = str(int(avg)) if avg == int(avg) else f"{avg:.6f}".rstrip("0").rstrip(".")
            return {"ok": True, "result": out_str, "exact": f"sum={sum(nums)}, count={len(nums)}, mean={out_str}", "kind": "mean"}

    # 3. Percentage change: from A to B
    m_pct = re.search(r"percentage\s+(?:increase|decrease|change)\s+from\s+(-?\d+(?:\.\d+)?)\s+to\s+(-?\d+(?:\.\d+)?)", low)
    if m_pct:
        a, b = Decimal(m_pct.group(1)), Decimal(m_pct.group(2))
        if a != 0:
            pct = ((b - a) / abs(a)) * 100
            out_str = str(int(pct)) if pct == int(pct) else f"{pct:.4f}".rstrip("0").rstrip(".")
            return {"ok": True, "result": f"{out_str}%", "exact": f"{out_str}%", "kind": "percentage_change"}

    # 4. Reverse percentage: original price before a single discount/markup/tax/increase/decrease
    pcts = re.findall(r"(\d+(?:\.\d+)?)\s*%", low)
    if len(pcts) == 1 and re.search(r"\b(?:original\s+price|before\s+(?:the\s+)?(?:discount|tax|markup|increase|decrease|price\s+hike|raise))\b", low):
        m_amt = re.search(r"(?:\$|rs\.?|inr|€|£)\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low) or re.search(
            r"\b(?:costs?|paid|for|is|to)\s+(\d+(?:,\d{3})*(?:\.\d+)?)\b", low
        )
        if m_amt:
            r = Decimal(pcts[0]) / 100
            amt = Decimal(m_amt.group(1).replace(",", ""))
            is_discount = bool(re.search(r"\b(?:discount|off|reduction|markdown|decrease|decreased)\b", low))
            factor = (1 - r) if is_discount else (1 + r)
            if factor > 0:
                orig = amt / factor
                out_str = str(int(orig)) if orig == int(orig) else f"{orig:.2f}"
                return {
                    "ok": True,
                    "result": out_str,
                    "exact": f"original_price = {amt} / {factor} = {out_str}",
                    "kind": "reverse_percentage",
                }

    # Sequential price adjustments use the running subtotal, rounded per invoice line.
    if len(pcts) >= 2:
        step = r"(\d+(?:\.\d+)?)\s*%\s*(discount|gst|tax|vat)\b"
        separator = r"[\s,]+(?:(?:then|apply|add|minus|plus|and|after|a|with|followed by)\s+)*"
        chain = re.fullmatch(
            r"(?:calculate\s+|compute\s+|what is\s+)?(?:[$\u20b9\u00a3\u20ac]|inr\s*)?"
            r"(\d+(?:,\d{3})*(?:\.\d+)?)" + rf"(?:{separator}{step})+" + r"[.?]?",
            _SUFFIX_RE.sub("", low).strip(),
        )
        if chain:
            subtotal = Decimal(chain[1].replace(",", ""))
            details = [f"base={subtotal}"]
            for percent, kind in re.findall(step, low):
                rate = Decimal(percent)
                if kind == "discount" and rate > 100:
                    return None
                amount = (subtotal * rate / 100).quantize(Decimal("0.01"))
                subtotal += -amount if kind == "discount" else amount
                details.append(f"{kind}={amount}")
            result = format(subtotal, ".2f").rstrip("0").rstrip(".")
            return {"ok": True, "result": result, "kind": "price_adjustments",
                    "exact": ", ".join(details + [f"total={result}"])}

    # 5. GST / tax / discount forward calculation
    if len(pcts) == 1 and re.search(r"\b(?:gst|tax|vat|discount)\b", low):
        m_amt = re.search(r"(?:\$|rs\.?|inr|₹|€|£)\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low) or re.search(
            r"\b(?:on|to|of|for|price|amount)\s+(\d+(?:,\d{3})*(?:\.\d+)?)\b", low
        ) or re.search(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s+(?:plus|with|after)\b", low)
        if m_amt:
            rate = Decimal(pcts[0]) / 100
            amt = Decimal(m_amt.group(1).replace(",", ""))
            tax_amt = (amt * rate).quantize(Decimal("0.01"))
            is_disc = bool(re.search(r"\bdiscount\b", low))
            final_amt = amt - tax_amt if is_disc else amt + tax_amt
            out_str = str(int(final_amt)) if final_amt == int(final_amt) else f"{final_amt:.2f}".rstrip("0").rstrip(".")
            tax_str = str(int(tax_amt)) if tax_amt == int(tax_amt) else f"{tax_amt:.2f}".rstrip("0").rstrip(".")
            return {
                "ok": True,
                "result": tax_str if re.search(
                    r"\b(?:(?:gst|vat|tax|discount)\s+amount|amount of (?:gst|vat|tax|discount)|"
                    r"(?:gst|vat|tax|discount) only|how much (?:gst|vat|tax|discount))\b", low
                ) else out_str,
                "exact": f"base={amt}, {'discount' if is_disc else 'gst/tax'}={tax_str}, total={out_str}",
                "kind": "gst_tax_discount",
            }

    return None


def _normalize_nl_math(raw: str) -> str:
    s = _SUFFIX_RE.sub("", (raw or "").strip())
    s = re.sub(r"\s*\((?:v|case|trial)\s*\d+\)\s*$", "", s, flags=re.IGNORECASE)
    # Strip trailing formatting instructions after a question mark (e.g. "What is 17 * 24 + 19? Reply with...")
    s = re.sub(r"\?\s+(?:reply|give|show|explain|answer|write|state|just|only)\b.*$", "", s, flags=re.IGNORECASE)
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


def expression_answer(raw):
    """Run a complete numeric list before the single-expression SymPy fallback."""
    from .calculations import expression_answer as batch
    return batch(raw)


def response_contains_math_result(text: str, expected_val: str) -> bool:
    """Verify whether the authoritative numerical result appears as the answer in the model's response."""
    if not text or not expected_val:
        return False
    def normalize(value):
        return re.sub(r"(?<=\d),(?=\d{3}\b)", "", value.replace("\u2212", "-").replace("**", ""))

    expected = normalize(expected_val.strip())
    visible = normalize(text)
    number = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
    scalar = re.fullmatch(rf"[$\u20ac\u00a3\u20b9]?\s*({number})\s*(%?)", expected)
    if not scalar:
        return expected in visible
    value = Decimal(scalar[1])
    token = rf"[$\u20ac\u00a3\u20b9]?\s*({number})(?!\d|\.\d)\s*(%?)"

    def matches(match):
        return Decimal(match[1]) == value and match[2] == scalar[2]

    # An explicit conclusion takes precedence over intermediate operands.
    conclusions = list(re.finditer(
        rf"\b(?:answer|result|total)\s*(?:is\b|[:=])\s*{token}", visible, re.I
    ))
    if conclusions:
        return matches(conclusions[-1])
    lead = re.match(rf"^\s*{token}", visible)
    if lead and not re.match(r"[-+*/=\u00d7\u00f7]", visible[lead.end():]):
        return matches(lead)
    numbers = list(re.finditer(rf"(?<![\w.]){token}", visible))
    return bool(numbers and matches(numbers[-1]))


def evaluate_math(expression_or_code: str, timeout: int = 10, *, cancelled=None) -> dict[str, Any]:
    """Execute deterministic Python math/data computation in an isolated subprocess."""
    raw = (expression_or_code or "").strip()
    if not raw or len(raw)>1000 or re.search(r"\d{40}",raw):
        return {"ok":False,"error":"Provide a short numeric expression."}

    if __package__ and any(delimiter in raw for delimiter in ("\n",";","|")):
        batch = expression_answer(raw)
        if batch and "=" in batch:
            return {"ok":True, "result":batch, "kind":"batch"}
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

    # Avoid starting a symbolic interpreter for exact arithmetic. The existing
    # bounded evaluator cross-checks the fraction against a decimal calculation.
    if __package__ and not eq_str and re.fullmatch(r"[\d.()+*/ \t-]+", code):
        from .calculations import arithmetic, display
        if cancelled and cancelled():
            return {"ok": False, "error": "Cancelled"}
        try:
            value = arithmetic(code)
            result = display(value).replace(",", "")
            if "/" not in result and len(result) <= 128:
                return {"ok": True, "result": result, "exact": str(value), "kind": "arithmetic"}
        except (ArithmeticError, SyntaxError, ValueError):
            pass

    try:
        with subprocess.Popen([sys.executable, "-I", __file__], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
            deadline = time.monotonic()+min(10,timeout)
            data=json.dumps([code,eq_str])
            try:
                while time.monotonic()<deadline:
                    if cancelled and cancelled():
                        return {"ok":False,"error":"Cancelled"}
                    try:
                        output,_=proc.communicate(data, timeout=.1)
                        if not proc.returncode:
                            return json.loads(output)
                        break
                    except subprocess.TimeoutExpired:
                        data=None
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
    except (ValueError, OSError, subprocess.TimeoutExpired):
        pass
    return {"ok":False, "error":"Unsupported expression or calculation limit reached."}


def calculate(code, equation):
    import sympy as sp
    import operator
    binary = {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
              ast.Div:operator.truediv,ast.Pow:operator.pow,ast.Mod:operator.mod,ast.FloorDiv:operator.floordiv}
    funcs = {"sqrt":sp.sqrt,"sin":sp.sin,"cos":sp.cos,"tan":sp.tan,"log":sp.log,
             "abs":sp.Abs,"factorial":sp.factorial,"isprime":sp.isprime,"exp":sp.exp}
    def expression(source):
        source = source.strip()
        tree = ast.parse(source,mode="eval")
        if len(list(ast.walk(tree)))>100:
            raise ValueError
        def visit(node):
            if isinstance(node,ast.Constant) and type(node.value) in (int,float):
                literal = ast.get_source_segment(source,node)
                if re.fullmatch(r"(?:\d+\.?\d*|\.\d+)",literal):
                    return sp.Rational(literal)
            if isinstance(node,ast.Name):
                if node.id=="pi": return sp.pi
                if node.id=="E": return sp.E
                if re.fullmatch("[a-zA-Z]",node.id): return sp.Symbol(node.id)
            if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
                return visit(node.operand)*(-1 if isinstance(node.op,ast.USub) else 1)
            if isinstance(node,ast.BinOp) and type(node.op) in binary:
                a,b=visit(node.left),visit(node.right)
                if isinstance(node.op,ast.Pow):
                    if not b.is_Integer or abs(b)>128 or (a.is_Rational and
                            max(int(a.p).bit_length(),int(a.q).bit_length())*abs(int(b))>8192):
                        raise ValueError
                return binary[type(node.op)](a,b)
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords and len(node.args)==1:
                name=node.func.id
                arg=visit(node.args[0])
                if name in ("factorial","isprime") and (not arg.is_Integer or arg<0 or arg>(500 if name=="factorial" else 10**15)):
                    raise ValueError
                return funcs[name](arg)
            raise ValueError
        return visit(tree.body)

    if equation:
        lhs,rhs=map(expression,equation.split("="))
        delta=lhs-rhs
        symbols=lhs.free_symbols|rhs.free_symbols
        if len(symbols)!=1: raise ValueError
        x,=symbols
        poly=sp.Poly(delta,x)
        if poly.degree()>4: raise ValueError
        if poly.is_zero:
            return dict(ok=True,result="Identity",exact="All values in the original domain")
        roots=sp.solve(delta,x)
        if any(sp.simplify(lhs.subs(x,v)-rhs.subs(x,v))!=0 for v in roots): raise ValueError
        result=", ".join(map(str,roots)) or "No solution"
        return dict(ok=True,result=result,exact=str(x)+" = "+result,latex=sp.latex(roots))
    result=expression(code)
    if isinstance(result,bool): return dict(ok=True,result=str(result),exact=str(result))
    if result.has(sp.nan,sp.zoo,sp.oo,-sp.oo): raise ValueError
    value=sp.N(result,15) if result.is_number and not result.is_Integer else result
    return dict(ok=True,result=str(value),exact=str(result),latex=sp.latex(result))


if __name__=="__main__":
    print(json.dumps(calculate(*json.load(sys.stdin))))
