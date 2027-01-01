"""Small, closed grammars for locally verifiable answers."""
import calendar
import re
from datetime import datetime, timedelta, timezone, date
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from decimal import Decimal as D, DecimalException, localcontext
from statistics import median
from math import gcd

INDIA = timezone(timedelta(hours=5, minutes=30), "Asia/Kolkata")
ZONES = {"india":"Asia/Kolkata","ist":"Asia/Kolkata","london":"Europe/London",
         "new york":"America/New_York","tokyo":"Asia/Tokyo","utc":"UTC","gmt":"UTC",
         "singapore":"Asia/Singapore","dubai":"Asia/Dubai","sydney":"Australia/Sydney"}

def local_clock(text="", now=None):
    suffix = re.search(r"\b(?:in |for |at )?([A-Za-z_]+/[A-Za-z_/+-]+|"+ "|".join(ZONES) +r")\s*[?.!]*$", text, re.I)
    offset = re.search(r"(?i)\s+(?:in |at )?(?:UTC|GMT)([+-])(\d{1,2})(?::?(\d\d))?[?.!]*$",text)
    if offset:
        hours, minutes = int(offset[2]), int(offset[3] or 0)
        if minutes>=60 or hours*60+minutes>840:
            raise ValueError("Invalid time zone offset")
        zone=timezone(timedelta(minutes=(hours*60+minutes)*(-1 if offset[1]=="-" else 1)))
        return (now or datetime.now(timezone.utc)).astimezone(zone),text[:offset.start()].strip()
    name = suffix[1] if suffix else "Asia/Kolkata"
    name = ZONES.get(name.lower(), name)
    try:
        zone = ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError):
        if name != "Asia/Kolkata":
            raise ValueError("Unknown time zone")
        zone = INDIA
    return (now or datetime.now(timezone.utc)).astimezone(zone), (text[:suffix.start()] if suffix else text).strip()

def month_shift(day, n):
    year, month = divmod(day.year*12 + day.month - 1 + n, 12)
    return date(year, month+1, min(day.day, calendar.monthrange(year, month+1)[1]))

def calendar_answer(text, now=None):
    stamp, request = local_clock(text, now)
    day = stamp.date()
    s = re.sub(r"^(?:what(?:'s| is)?|tell me|is|does|do|give me|what will be) (?:the )?", "", request.lower().rstrip(" ?!."))
    s = re.sub(r"^(?:what day will|which day is|what day is|day will) (.+?) be$",r"\1",s)
    s = re.sub(r"^(?:how many days are (?:there )?|how many days are left )until ", "days until ", s)
    s = s.replace("new year’s","new year's").replace("day after tmrw","day after tomorrow")
    s = re.sub(r"\b(?:tmrw|tomorow|tommorow|tmr)\b","tomorrow",s)
    m = re.fullmatch(r"(?:days|how many days|difference in days) (?:between|from) (\d{4}-\d\d-\d\d) (?:and|to) (\d{4}-\d\d-\d\d)", s)
    if m:
        return f"{abs((date.fromisoformat(m[2])-date.fromisoformat(m[1])).days)} days"
    if s in ("last week","next week"):
        monday=day+timedelta(days=(-7 if s=="last week" else 7)-day.weekday())
        return f"{monday:%B %d, %Y} to {monday+timedelta(days=6):%B %d, %Y} (Monday–Sunday)."
    if s in ("days left this year","days remaining this year","days left this month","days remaining this month"):
        end = month_shift(day.replace(day=1),1) if s.endswith("month") else date(day.year+1,1,1)
        return f"{(end-day).days-1} days after today."
    if s in ("date","day","day of the week","day is it","date is it","day is it today","date is it today","today's day"):
        s = "today"
    if s in ("time","current time","time is it","time now","time is it now","local time"):
        return stamp.strftime("%I:%M %p %Z (%A, %B %d, %Y)")
    s = re.sub(r"^how old am i if i was born on ","age from ",s)
    m = re.fullmatch(r"(?:how old am i (?:if i was )?born (?:on )?|age (?:of |from )?)(\d{4}-\d\d-\d\d)",s)
    if m:
        born = date.fromisoformat(m[1])
        if born <= day:
            return f"{day.year-born.year-((day.month,day.day)<(born.month,born.day))} years old."
        return None
    m = re.fullmatch(r"(?:how many )?days (?:remaining |left )?(?:until|to|in) (new ?year(?:'s day)?|this year|this month|\d{4}-\d\d-\d\d)",s)
    if m:
        end = (month_shift(day.replace(day=1),1) if m[1]=="this month" else
               date.fromisoformat(m[1]) if m[1][0].isdigit() else date(day.year+1,1,1))
        return f"{(end-day).days} days from {day.isoformat()} to {end.isoformat()}."
    offsets = {"today":0,"tomorrow":1,"yesterday":-1,"day after tomorrow":2,
               "last week":-7,"next week":7}
    s = s.replace("today's date","today").replace("current date","today")
    s = re.sub(r"^(?:date|day(?: of the week)?)(?: is| will it be| on)? ","",s)
    s = re.sub(r" (?:date|fall on)$","",s)
    s = s.replace("the day after tomorrow","day after tomorrow")
    holiday = re.search(r"\bnew ?year(?:'?s)?(?: day)?\b",s)
    if holiday:
        s = (s[:holiday.start()] + s[holiday.end():]).strip()
        if s in ("when is","when is the next","when's","when is next"):
            target = date(day.year + int((day.month,day.day)!=(1,1) or "next" in s),1,1)
            return target.strftime("%A, January 1, %Y")

    m = re.fullmatch(r"(\d{1,5}) (day|week|month|year)s? (before|after|from) (today|\d{4}-\d\d-\d\d)",s)
    if m:
        n = int(m[1]) * (-1 if m[3]=="before" else 1)
        base = day if m[4]=="today" else date.fromisoformat(m[4])
        target = month_shift(base,n*(12 if m[2]=="year" else 1)) if m[2] in ("month","year") else base+timedelta(days=n*(7 if m[2]=="week" else 1))
    elif s in offsets:
        target = day + timedelta(days=offsets[s])
    elif s in ("next month","next year"):
        target = month_shift(day,1 if s=="next month" else 12)
        return target.strftime("%B %Y" if s=="next month" else "%Y")
    elif re.fullmatch(r"\d{4}-\d\d-\d\d",s) and "day" in text.lower():
        target = date.fromisoformat(s)
    else:
        return None
    formatted = f"{target:%A}, {target:%B} {target.day}, {target.year}"
    if holiday:
        return ("Yes! " + formatted + " is New Year's Day." if (target.month,target.day)==(1,1)
                else "No. " + formatted + " is not New Year's Day.")
    return formatted

def number_answer(text):
    s = re.sub(r"^(?:what is|calculate|find|convert) (?:the )?","",text.lower().strip().rstrip("?"))
    num = r"(\d{1,12}(?:\.\d{1,8})?)"
    def fmt(value):
        return format(value, "f").rstrip("0").rstrip(".") if "." in str(value) else format(value,"f")
    m = re.fullmatch(r"([$₹£€])"+num+r" *([+-]) *([$₹£€]?)"+num,s)
    if m and (not m[4] or m[1]==m[4]):
        a,b = D(m[2]),D(m[5])
        result = a+b if m[3]=="+" else a-b
        if (result-b if m[3]=="+" else result+b)==a:
            return m[1]+fmt(result)
    m = re.fullmatch(num+r"% (of|off|discount on|increase on|profit on|loss on) ([$₹£€]?)"+num,s)
    if m:
        amount = D(m[4])
        change = amount*D(m[1])/100
        total = change if m[2]=="of" else amount+(change if m[2] in ("increase on","profit on") else -change)
        return m[3]+fmt(total)
    gst = re.fullmatch(r"(?:add )?"+num+r"%\s*gst (?:on|to) ([$₹£€]?)"+num,s)
    if gst:
        tax=(D(gst[3])*D(gst[1])/100).quantize(D("0.01"))
        return f"GST = {gst[2]}{fmt(tax)}. Total = {gst[2]}{fmt(D(gst[3])+tax)}."
    m = re.fullmatch(r"simple interest on ([$₹£€]?)"+num+r" at "+num+r"% for "+num+r" years?",s)
    if m:
        return m[1]+fmt(D(m[2])*D(m[3])*D(m[4])/100)
    m = re.fullmatch(r"(?:simplify |reduce )?(\d{1,12}):(\d{1,12})",s)
    if m and int(m[2]) and s.startswith(("simplify ","reduce ")):
        a,b=map(int,m.groups())
        g=gcd(a,b)
        return f"{a//g}:{b//g}"
    m = re.fullmatch(r"(mean|average|median|sum) of (-?\d+(?:\.\d+)?(?:, *-?\d+(?:\.\d+)?)+)",s)
    if m:
        values=list(map(D,m[2].split(",")))
        return fmt(median(values) if m[1]=="median" else sum(values)/(len(values) if m[1]!="sum" else 1))
    storage = re.fullmatch(num+r"\s*([kmgt]i?b)\s+(?:to|in)\s+([kmgt]i?b)",s)
    if storage:
        def factor(unit):
            return (1024 if "i" in unit else 1000)**("kmgt".index(unit[0])+1)
        return fmt(D(storage[1])*factor(storage[2])/factor(storage[3]))+" "+storage[3].upper().replace("I","i")
    units = ({"g":1,"kg":1000,"mg":D(".001")},{"mm":1,"cm":10,"m":1000,"km":1000000},
             {"ml":1,"l":1000},{"seconds":1,"minutes":60,"hours":3600,"days":86400})
    m = re.fullmatch(num+r" *([a-z]+) (?:to|in) ([a-z]+)",s)
    if m:
        for group in units:
            if m[2] in group and m[3] in group:
                result = D(m[1])*group[m[2]]/group[m[3]]
                if abs(result*group[m[3]]-D(m[1])*group[m[2]]) <= D("1e-35"):
                    return fmt(result)+" "+m[3]
    m = re.fullmatch(r"(?:time difference between |duration from )(\d\d?:\d\d) (?:and|to) (\d\d?:\d\d)",s)
    if m:
        a,b = (datetime.strptime(v,"%H:%M") for v in m.groups())
        minutes = int((b-a).seconds/60)
        return f"{minutes//60} h {minutes%60} min" + (" (overnight)" if b<a else "")

def verified_answer(text, now=None):
    from .calculations import shift_capacity, capacity_profit, date_answer, quadratic, sales_answer
    if not 1 <= len(text) <= 5000:
        return None
    try:
        with localcontext() as ctx:
            ctx.prec = 64
            from .section_support import calendar_facts, grounded_facts
            factual = grounded_facts(text) or calendar_facts(text)
            if factual:
                return factual
            return (shift_capacity(text) or capacity_profit(text) or sales_answer(text) or quadratic(text) or date_answer(text,now)
                    or calendar_answer(text.strip(),now) or number_answer(text))
    except (ValueError, DecimalException, OverflowError):
        return None


def scalar_followup(prompt, history):
    """Resolve a narrow numeric reference only against the immediately preceding answer."""
    if not history or history[-1].get("role") != "assistant":
        return None
    value = history[-1].get("content", "").strip()
    if not re.fullmatch(r"\d{1,12}(?:\.\d{1,8})?", value):
        return None
    match = re.fullmatch(
        r"(?i)\s*(?:(?:and|then)\s+)?(?:(?:what is|what's|calculate|find)\s+)?"
        r"(\d{1,12}(?:\.\d{1,8})?)\s*(?:%|percent)\s+(of|off)\s+"
        r"(?:it|that|this|(?:that|the|this) (?:total|result|amount|number|answer))\s*[?.!]?\s*",
        prompt,
    )
    if match:
        return number_answer(f"{match[1]}% {match[2]} {value}")
    return None
