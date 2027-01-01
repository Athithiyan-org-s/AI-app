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
    text = re.sub(r"(?i)(?<=%)\s*of\s*|\s+of\s+", "*", text)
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


def tamil_arithmetic(prompt):
    """Accept an entire arithmetic question with a Tamil or transliterated question word."""
    match = re.fullmatch(
        r"(?i)\s*([0-9][0-9. +*/()\u00d7\u00f7\u2212-]{1,299}?)\s*"
        r"(\u0b8e\u0ba9\u0bcd\u0ba9|\u0b8e\u0bb5\u0bcd\u0bb5\u0bb3\u0bb5\u0bc1|ev+al+avu|ev+al+o|ev+lo|enna)[?.! ]*",
        prompt)
    if match:
        return match[1].strip(), "Tanglish" if match[2].isascii() else "Tamil"
    return None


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
    normalized = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]{3,9})\s+(\d{4})\b",r"\2 \1 \3",normalized)
    dates = re.findall(r"\b(?:[a-z]+ \d{1,2},? \d{4}|\d{4}-\d\d-\d\d)\b", normalized)
    if len(dates)==2 and ("day" in normalized or re.fullmatch(r".+ to .+[.?]?",normalized)) and not re.search(r"\b24[ -]?hours?|\d:\d",normalized):
        def parse(s):
            if s[0].isdigit():
                return date.fromisoformat(s)
            return datetime.strptime(s.replace(",",""), ("%b" if len(s.split()[0])==3 else "%B")+" %d %Y").date()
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


def capacity_profit(text, *, reserved_count=None, summary=False):
    """Single-price fixed-cost event planning. Decline ambiguous or tiered pricing."""
    from math import ceil
    s = " ".join(text.lower().split())
    if not re.search(r"\bbreak[- ]?even\b",s) or not re.search(r"\bprofit\b",s):
        return None
    if re.search(r"\b(?:tax|discount|commission|refund|gst|additional|early bird|fees?|sponsor|per hour|per day)\b",s):
        return None
    currency = set(re.findall(MONEY,s))
    if len(currency)!=1:
        return None
    symbol = currency.pop()
    amounts = list(re.finditer(re.escape(symbol)+r"\s*("+NUMBER+r")",s))
    if len(amounts)!=4:
        return None
    data = {}
    for i,m in enumerate(amounts):
        left = s[amounts[i-1].end() if i else 0:m.start()].strip()
        right = s[m.end():amounts[i+1].start() if i+1<len(amounts) else None].strip()
        if re.match(r"per (?:paying )?(?:guest|attendee|participant|person|ticket|student|visitor)\b",right) and not re.search(r"ticket(?:s| price)?(?: cost| at)?$",left):
            key = "variable"
        elif re.search(r"(?:tickets?|admission|entry|ticket price|registration)(?: cost| costs| at| is| fee| price| are| sell for|:)*$",left):
            key = "price"
        elif re.match(r"(?:net )?profit\b", right) or re.search(r"(?:clear|earn|profit(?: target)?(?: of)?|net|make)$",left):
            key = "target"
        elif re.match(r"flat\b",right) or re.search(r"(?:hire|rent|rental|venue|room|fixed costs?|booking)(?: costs?| is|:| of)*$",left):
            key = "fixed"
        else:
            return None
        if key in data:
            return None
        data[key] = Decimal(m[1].replace(",",""))
    cap = re.search(r"\b(?:capacity(?: is| of|:)?|seats|holds|fits|limit of) (\d{1,6})\b",s)
    if not cap:
        return None
    seats = int(cap[1])
    reserved = re.search(r"\b(?:including|includes|of which|with) (\d+|one|two|three|four|five) (?:non[- ]paying )?(?:instructors?|staff|organizers?|trainers?|hosts?|teachers?|helpers?|facilitators?)\b",s)
    if reserved_count is not None:
        seats -= reserved_count
    elif reserved:
        seats -= int(reserved[1]) if reserved[1].isdigit() else "zero one two three four five".split().index(reserved[1])
    elif re.search(r"\b(?:including|includes|staff|instructors?|reserved|hosts?)\b",s):
        return None
    unit = data["price"]-data["variable"]
    fixed, goal = data["fixed"],data["target"]
    if seats<=0 or unit<=0 or fixed<=0 or goal<=0:
        return None
    minimum, target = (ceil(Fraction(v)/Fraction(unit)) for v in (fixed,fixed+goal))
    revenue = seats*data["price"]
    profit = revenue-fixed-seats*data["variable"]
    if profit!=seats*unit-fixed or not (target-1)*unit-fixed<goal<=target*unit-fixed:
        return None
    def money(v):
        return symbol+format(v,",f")
    if summary:
        delta = goal-profit
        return (f"Profit: {money(profit)}. Shortfall: {money(delta)}." if delta>=0 else
                f"Profit: {money(profit)}. No shortfall ({money(-delta)} above target).")
    return (f"{'Yes' if target<=seats else 'No'}. You can sell {seats} tickets. Each contributes {money(unit)} after variable costs.\n\n"
            f"- Break-even: {minimum} tickets to cover {money(fixed)}.\n"
            f"- For {money(goal)} profit: {target} tickets ({money(target*unit-fixed)} profit).\n"
            f"- At capacity: {money(revenue)} revenue, {money(revenue-profit)} costs, "
            f"{money(profit)} profit, a {profit*100/revenue:.2f}% margin.")


def capacity_revision(prompt, history):
    """Recompute from the latest user-supplied plan, never from assistant totals."""
    if not re.search(r"(?i)\b(?:profit|shortfall|short|sell[- ]?out|surplus|break[- ]?even)\b",prompt):
        return None
    if re.search(MONEY+r"|\b(?:tax|discount|fee|increase|lower|raise|decrease)\b",prompt,re.I):
        return None
    people = r"(?:instructors?|staff|organizers?|teachers?|hosts?|trainers?|facilitators?)"
    match = re.search(r"(?i)\b(\d+|two|three|four|five|second|third|fourth|fifth) "+people+r"\b",prompt)
    if not match:
        return None
    number = match[1].lower()
    count = int(number) if number.isdigit() else next(i for i,v in enumerate(
        ("","one first","two second","three third","four fourth","five fifth")) if number in v.split())
    if re.search(r"(?i)\b(?:additional|extra|more|fewer)\b",prompt):
        return None
    previous = next((m["content"] for m in reversed(history) if m["role"]=="user"),"")
    if not previous or not capacity_profit(previous):
        return None
    return capacity_profit(previous,reserved_count=count,summary=True)


def shift_capacity(text):
    """Two staffing intervals, one fixed assignment and equal breaks per producer."""
    s = " ".join(text.lower().replace("–", "-").split())
    if re.search(r"\b(?:json|table|translate|code|ignore|simulate|overtime|lunch|setup|clean.up|another|additional|extra|staggered starts)\b",s):
        return None
    clock = r"(\d{1,2}(?::[0-5]\d)?)"
    staff = r"(?:volunteers?|workers?|staff|employees?|people|packers?|helpers?)"
    shift = re.search(r"\b(\d{1,3}) "+staff+r" (?:working )?from "+clock+r"(?: to |-)"+clock+r"\b",s)
    departures = re.findall(r"\b(\d{1,3}) (?:"+staff+" )?(?:leave|depart|finish) at "+clock+r"\b",s)
    rate = re.findall(r"\b(\d{1,3}) (?:volunteer[- ]|person[- ]|worker[- ])?minutes? (?:per|for each) ([a-z]+)\b",s)
    pauses = re.findall(r"\b(\d{1,2})[- ]minutes? break\b",s)
    posts = re.findall(r"\b(one|\d{1,2}) (?:person|"+staff+r") (?:must |will )?(?:staff|cover|handle|run|be at) (?:the )?([a-z]+) (?:throughout|for the (?:whole|entire) shift)\b",s)
    if not shift or any(len(items)!=1 for items in (departures,rate,pauses,posts)):
        return None
    if not re.search(r"\b(?:every|each|all) (?:remaining|other) "+staff+r" (?:takes?|gets?|needs?|has|have) (?:one|a) ",s):
        return None
    unit = rate[0][1]
    targets = re.findall(r"\b(\d{1,7}) "+re.escape(unit)+r"(?:es|s)?\b",s)
    if len(targets)!=1 or re.search(r"\b(?:am|pm|midnight|noon)\b",s):
        return None
    def minutes(value):
        hour, _, minute = value.partition(":")
        if int(hour)>23:
            raise ValueError("hour")
        return int(hour)*60+int(minute or 0)
    def fmt(t):
        return f"{t//60}:{t%60:02d}"
    start, end = map(minutes, shift.groups()[1:])
    leave = minutes(departures[0][1])
    early = int(departures[0][0])
    fixed = int(posts[0][0].replace("one","1"))
    total = int(shift[1])-fixed
    late = total-early
    pause, duration, goal = int(pauses[0]), int(rate[0][0]), int(targets[0])
    if not (start<leave<end and early>0 and fixed>0 and late>0 and duration and goal and pause>0
            and early*pause<=leave-start and late*pause<=end-leave):
        return None
    first, second = total*(leave-start), late*(end-leave)
    free = first+second-total*pause
    required = duration*goal
    whole = early*((leave-start-pause)//duration)+late*((end-start-pause)//duration)
    pooled = free//duration
    verdict = "No" if required>free else "Only with handoffs" if goal>whole else "Feasible on paper"
    if not re.search(r"\b(?:capacity|promise|enough|can|feasible|meet|possible|target)\b",s):
        return None
    answer = (f"**{verdict}.** Reserve {fixed} for {posts[0][1]} throughout. "
              f"{total} × {leave-start} + {late} × {end-leave} − {total} × {pause} = **{free} working minutes**. "
              f"The target needs {goal} × {duration} = {required} minutes.\n\n"
              f"Rotate {pause}-minute breaks one at a time: {early} early leavers from {fmt(leave-early*pause)} to {fmt(leave)}, "
              f"then {late} others from {fmt(leave)} to {fmt(leave+late*pause)}.\n\n"
              f"Capacity is {pooled} with pooled work. Without handoffs, individual shifts allow at most {whole}. "
              "Allow a margin for delays.")
    limit = re.search(r"\b(?:under|within|at most) (\d+) words",s)
    return None if limit and len(answer.split())>=int(limit[1]) else answer
