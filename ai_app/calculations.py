"""Bounded numeric operations. No generated code or dynamic expression evaluation."""
import ast
import operator
import re
from decimal import Decimal, localcontext
from fractions import Fraction
from math import isqrt

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
MONEY = r"[$₹€£]"
NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"


def display(value):
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return f"{value.numerator:,}"
        denominator = value.denominator
        for factor in (2, 5):
            while denominator % factor == 0:
                denominator //= factor
        if denominator != 1:
            return str(value)
        with localcontext() as ctx:
            ctx.prec = 256
            value = Decimal(value.numerator) / Decimal(value.denominator)
    s = format(value, ",f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def arithmetic(expression):
    if len(expression) > 300 or re.search(r"\d{32}", expression):
        raise ValueError
    text = expression.translate(str.maketrans("×÷−", "*/-"))
    text = re.sub(MONEY, "", text).strip()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"(?i)\s+of\s+", "*", text)
    text = re.sub(r"(?i)(?<=\d)\s*x\s*(?=\d)", "*", text)
    text = re.sub(r"(\d*\.?\d+)\s*%", r"(\1/100)", text)
    if not re.fullmatch(r"[\d.()+*/ \t-]+", text):
        raise ValueError
    root = ast.parse(text, mode="eval").body
    if not isinstance(root, ast.BinOp) or sum(1 for _ in ast.walk(root)) > 120:
        raise ValueError

    def solve(node, number):
        if isinstance(node, ast.Constant):
            return number(ast.get_source_segment(text, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * solve(node.operand, number)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](solve(node.left, number), solve(node.right, number))
        raise ValueError

    with localcontext() as ctx:
        ctx.prec = 256
        value = solve(root, Fraction)
        check = solve(root, Decimal)
        if abs(check - Decimal(value.numerator)/value.denominator) > Decimal("1e-60"):
            raise ValueError
    return value


def expression_answer(prompt):
    if len(prompt) > 12000 or "\x60" in prompt:
        return
    prompt = re.sub(r"(?<=\d)\.(?=\s*(?:\n|$))", "", prompt)
    prompt = re.sub(r"(?i)\bmultiplied by\b|\btimes\b","×",prompt)
    prompt = re.sub(r"(?i)\bdivided by\b","÷",prompt)
    prompt = re.sub(r"(?i)\bplus\b","+",prompt)
    prompt = re.sub(r"(?i)\bminus\b","-",prompt)
    lines = re.split(r"(?i)[;\n|]|\s+(?:and|then|also)\s+|,\s+(?=\d)", prompt)
    rows, unknown, symbols = [], [], set()
    total_requested = bool(re.search(r"(?i)\b(?:total|sum)\b", prompt))
    for line in lines:
        s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip().rstrip("?:= ").strip()
        if not s or re.fullmatch(r"[-: ]+", s):
            continue
        s = re.sub(r"(?i)^(?:row|item|expression|question|part|case)?\s*(?:[a-z]|\d+)\s*[:)]\s+", "", s)
        s = re.sub(r"(?i)\s+(?:and\s+)?(?:show|give|include|calculate) (?:me )?(?:the )?(?:grand )?total[.!]?$", "", s)
        if not s:
            continue
        s = re.sub(r"(?i)^(?:(?:please|can you|could you|calculate|what is|how much is|compute|evaluate|solve|find|show|the|each|these|following|expressions?|results?|values?|amounts?|sum|their|give|me|total|grand|in|a|table|of|and|add|up|answers?|for|separately|individually|numbers|multiply|both|with|include|arithmetic|calculations?|step by step|rows?|below|together|list|what are|respectively|and their total)\b[ :,\t]*)+", "", s)
        if not s or re.fullmatch(r"[\d]+", s) and "|" in prompt:
            continue
        if not re.fullmatch(r"(?i)[\d$₹€£ .,%()+*/÷×−x\t-]+(?:of\s+[\d$₹€£., ]+)?", s):
            if "|" in prompt and not re.search(r"\d", s):
                continue
            return
        if re.fullmatch(r"\d{4}-\d\d-\d\d", s):
            return
        try:
            value = arithmetic(s)
        except ZeroDivisionError:
            return "Division by zero is undefined. Check the denominator in " + s + "."
        except (ValueError, SyntaxError, ArithmeticError, RecursionError):
            unknown.append(s)
            continue
        symbols.update(re.findall(MONEY, s))
        rows.append((s, value))
    if not rows:
        if len(unknown)>1 and all(re.search(r"[\d)][ ]*[×÷+*/-]",v) for v in unknown):
            return "I couldn't validate these expressions. Please check the operators and parentheses."
        return
    if len(symbols)>1:
        return "Please specify a common currency or exchange rates before combining currencies."
    if unknown:
        if len(lines) == 1:
            return
        known = [f"{s} = {display(value)}" for s,value in rows]
        known.append("No combined total. I couldn't validate: "+", ".join(unknown))
        return "  \n".join(known)
    if len(rows)==1 and not total_requested and "|" not in prompt and not re.search(r"(?i)\btable\b",prompt):
        return (next(iter(symbols)) if len(symbols)==1 else "") + display(rows[0][1])
    unit = next(iter(symbols)) if len(symbols) == 1 else ""
    table = bool(re.search(r"\btable\b", prompt, re.I) or "|" in prompt)
    output = ["| Expression | Result |", "|---|---:|"] if table else []
    if len(rows) > 1 and len(symbols) <= 1 and not re.search(r"(?i)\b(?:no|without) total\b", prompt):
        rows.append(("Total", sum(x for _, x in rows)))
    for label, value in rows:
        rendered = (unit if label == "Total" or re.search(MONEY, label) else "") + display(value)
        output.append(f"| {label} | {rendered} |" if table else f"{label} = {rendered}")
    return ("\n" if table else "  \n").join(output)


def quadratic(text):
    m = re.search(r"(?im)^\s*(?:solve\s*:?\s*)?([+-]?\d*)\s*([a-z])(?:²|\^2)\s*([+-])\s*(\d*)\2\s*([+-])\s*(\d+)\s*=\s*0[.?\s]*$", text)
    if not m or len(m[0]) > 150:
        return
    a = int(m[1]+"1" if m[1] in ("", "+", "-") else m[1])
    b, c = int(m[3]+(m[4] or "1")), int(m[5]+m[6])
    d = b*b - 4*a*c
    if not a or d < 0 or isqrt(d)**2 != d:
        return
    roots = sorted({Fraction(-b+sign*isqrt(d), 2*a) for sign in (-1, 1)})
    if any(a*x*x+b*x+c != 0 for x in roots):
        return
    return (f"Discriminant = ({b})² − 4({a})({c}) = {d}.\n\n"
            f"{m[2]} = ({-b} ± √{d}) / ({2*a}).\n\n"
            + "\n\n".join(f"**{m[2]} = {x}**. Substitution gives {a}({x})² + ({b})({x}) + ({c}) = 0." for x in roots))


def sales_answer(text, update=""):
    text = re.sub(rf"(?i)\b({NUMBER})\s+(\w+)\s+(?:were\s+)?(?:purchased|bought)\s+(?:at|for)\b",r"bought \1 \2 at", text)
    purchase = re.search(rf"(?i)\b(?:purchases?|purchased|buys?|bought)\s+({NUMBER})\s+\w+\s+(?:at|for)\s*({MONEY}?)({NUMBER})\s*(?:each|per \w+)", text)
    groups = re.findall(r"(?i)(\d+(?:\.\d+)?)%\s+(?:\w+\s+){0,6}?(\d+(?:\.\d+)?)%\s+(profit|loss|gain)", text)
    if not purchase or not groups or len(text) > 5000 or len(text.split("%"))-1 != 2*len(groups):
        return
    if re.search(r"(?i)\b(?:tax|gst|commission|salvage|interest|refund|resale)\b", text):
        return
    def num(s):
        return Fraction(s.replace(",", ""))
    quantity, unit, price = num(purchase[1]), purchase[2], num(purchase[3])
    if not quantity or not price:
        return
    costs = {}
    expense = rf"(?i)\b(transportation|transport|shipping|packaging|packing|rent|insurance|delivery|labou?r|operating)\s*(?:costs?|expenses?|fees?|charges?)?\s*(?:are|is|to|of|:|=)?\s*{MONEY}?({NUMBER})"
    for key, value in re.findall(expense, text):
        key = key.lower()
        if key in costs and costs[key] != num(value):
            return
        costs[key] = num(value)
    if "operating" in costs and len(costs)>1:
        return
    if len(re.findall(MONEY, text)) > 1+len(re.findall(expense, text)):
        return
    base = quantity * price
    sold = revenue = Fraction(0)
    lines = ["| Sales | Quantity | Unit price | Revenue |", "|---|---:|---:|---:|"]
    for share, rate, kind in groups:
        n = quantity*num(share)/100
        p = price*(1+(-1 if kind.lower()=="loss" else 1)*num(rate)/100)
        if n.denominator != 1 or p < 0:
            return
        sold += n
        subtotal = n*p
        change = price*n*num(rate)/100
        if subtotal != price*n + (-change if kind.lower()=="loss" else change):
            return
        revenue += subtotal
        lines.append(f"| {share}% at {rate}% {kind} | {display(n)} | {unit}{display(p)} | {unit}{display(n*p)} |")
    rest = quantity-sold
    if rest < 0 or (rest and not re.search(r"(?is)remain\w*[^.]*damaged", text)):
        return
    if rest:
        lines.append(f"| Damaged | {display(rest)} | — | 0 |")
    def totals(items):
        extra = sum(items.values())
        investment = base+extra
        gross = revenue-base
        net = gross-extra
        if net+investment != revenue:
            raise ArithmeticError
        return [base,extra,investment,revenue,gross,net,100*net/investment]
    columns = [totals(costs)]
    if update:
        changes = {k.lower():num(v) for k,v in re.findall(expense, update)}
        if not changes or not changes.keys() <= costs.keys() or re.search(r"\d\s*%", update):
            return
        columns.append(totals({**costs, **changes}))
    lines += ["", "| Measure | Original | Updated |" if update else "| Measure | Value |",
              "|---|---:|---:|" if update else "|---|---:|"]
    for i,label in enumerate(["Purchase cost (including damaged stock)", "Operating costs", "Total investment",
                              "Revenue", "Gross profit", "Net profit", "Net profit / investment"]):
        cells = [f"{Decimal(col[i].numerator)/col[i].denominator:.2f}%" if i==6 else unit+display(col[i]) for col in columns]
        lines.append("| "+label+" | "+" | ".join(cells)+" |")
    lines.extend(["", "Gross profit uses the full purchase cost. Net profit deducts operating costs once. "
                  "The percentage uses purchase cost plus operating costs as the investment."])
    return "\n".join(lines)


def date_answer(text, now=None):
    from .local_answers import local_clock
    from datetime import datetime, date, timedelta
    normalized = " ".join(text.lower().split())
    dates = re.findall(r"\b(?:[a-z]+ \d{1,2},? \d{4}|\d{4}-\d\d-\d\d)\b", normalized)
    if len(dates)==2 and ("day" in normalized or re.fullmatch(r".+ to .+[.?]?",normalized)) and not re.search(r"\b24[ -]?hours?|\d:\d",normalized):
        def parse(s):
            return date.fromisoformat(s) if s[0].isdigit() else datetime.strptime(s.replace(",",""), "%B %d %Y").date()
        try:
            n = abs((parse(dates[1])-parse(dates[0])).days)
            return f"{n} calendar day" + ("s" if n!=1 else "")
        except ValueError:
            return
    if not dates and "today" in normalized and "tomorrow" in normalized and re.search(r"new year|newyear",normalized):
        zone = re.search(r"\b[A-Za-z_]+/[A-Za-z_/]+|(?:UTC|GMT)[+-]\d{1,2}(?::\d\d)?", text)
        day = local_clock("in "+(zone[0] if zone else "Asia/Kolkata"), now)[0].date()
        tomorrow = day+timedelta(days=1)
        days = (date(day.year+1,1,1)-day).days
        return (f"Today is {day:%A, %B %d, %Y}. Tomorrow is {tomorrow:%A, %B %d, %Y}. "
                f"New Year’s Day is {days} calendar {'day' if days==1 else 'days'} away.")


def inconsistent_equations(text):
    """Check explicit standalone equalities, not estimates, prose, dates or code."""
    for line in text.splitlines():
        formula = re.fullmatch(r"\s*([\d(₹£€$][\d₹£€$., +×÷*/%()-]{2,250})\s*=\s*[$₹€£]?(-?[\d,.]+)\s*",line)
        if not formula:
            continue
        try:
            if arithmetic(formula[1]) != Fraction(formula[2].replace(",","")):
                return True
        except (ValueError,ArithmeticError,SyntaxError,RecursionError):
            continue
    return False
