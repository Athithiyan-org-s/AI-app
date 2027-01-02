"""Request-local section parsing and bounded, non-generative checks."""
import calendar
import re

LANG = r"(?:simple |natural |plain |spoken )?(?:english|tamil|tanglish)"
LIST = re.compile(r"(?i)\b"+LANG+r"(?:\s*(?:[,;/&•*-]|\d+[.)]|\band\b|\n)\s*(?:[-*•]|\d+[.)])?\s*(?:and\s+)?"+LANG+r"\b)+")
def language_list(text):
    if len(re.findall(r"(?m)^#{1,3}\s+\S", text or "")) >= 2:
        return []
    match = LIST.search(text)
    if match and re.search(r"(?i)\b(?:in|using|into|languages?|separately|versions?|explain|translate|write|respond|answer)\b",text[:match.start()]):
        if re.search(r"^[ \t]*(?:localization|translation|support|interface|ui|voice)\b", text[match.end():], re.I):
            return []
        names=re.findall(r"(?i)\b(?:english|tamil|tanglish)\b",match[0])
    else:
        # Separate clauses such as "Write a Tamil notice. Then give a Tanglish version."
        names=[]
        for item in re.finditer(r"(?i)\b(english|tamil|tanglish)\b", text):
            prefix=text[:item.start()].lower()
            if re.search(r"\b(?:no|not|without|except|avoid|from|instead of)\s+(?:an? )?$",prefix):
                continue
            if re.search(r"\b(?:write|draft|compose|give|provide|translate|send|include|add|produce|reply|explain|also|then)\b[^.!?\n]{0,85}$",prefix):
                names.append(item[1])
    names=list(dict.fromkeys(x.title() for x in names))
    return names if len(names)>1 else []


def language_variant(text,lang):
    if LIST.search(text):
        return LIST.sub(lang,text,count=1)
    cleaned=re.sub(r"(?i)\b(?:no|without|avoid)\s+(?:an? )?(?:english|tamil|tanglish)\s+(?:translation|version)\b\.?", "",text)
    cleaned=re.sub(r"(?i)\b(?:english|tamil|tanglish)\b",lang,cleaned)
    return cleaned.strip()


def mask_nested(text):
    # Keep every original offset. A nested example must not become a new task.
    out, fence = [], ""
    for line in text.splitlines(True):
        body = line.strip()
        marker = re.match(r"(\x60{3,}|~{3,})",body)
        hide = bool(fence or marker or re.fullmatch(r"(?i)\d+[.)]\s*"+LANG+r"[.:]?",body))
        if fence and re.fullmatch(re.escape(fence)+re.escape(fence[0])+r"*",body):
            fence = ""
        elif not fence and marker:
            fence = marker[1]
        out.append(re.sub(r"[^\n]"," ",line) if hide else line)
    return "".join(out)

def heading(body):
    topic = " ".join(body.split())
    if re.search(r"(?i)\b(?:comparison table|compare|difference between)\b",topic):
        return "Comparison"
    if re.search(r"(?i)\b(?:introduce myself|introduction|interview)\b",topic):
        return "Introduction"
    if re.search(r"(?i)\b(?:architecture|design|build)\b",topic):
        return "System design"
    if re.search(r"(?i)\b(?:function|program|script)\b",topic):
        return "Implementation"
    if re.search(r"(?i)\bjson\b",topic):
        return "Structured data"
    subject = re.match(r"(?i)(?:explain|define|describe|summarize)\s+(.+?)(?:\s+(?:in|using|separately|with|for)\b|[.?!:]|$)",topic)
    if subject and re.fullmatch(r"[\w+-]+(?: [\w+-]+){0,4}",subject[1]):
        name = subject[1]
        return name[:1].upper()+name[1:]
    for pattern,title in (
        (r"\b(?:leap year|calendar|date|tomorrow)\b","Calendar"),
        (r"\b(?:profit|loss|revenue)\b","Financial analysis"),
        (r"\b(?:correct|verify)\b","Fact check"),
        (r"\b(?:calculate|evaluate|solve)\b","Calculations"),
        (r"\b(?:my details|personal|recall|about me)\b","Profile"),
    ):
        if re.search(pattern,topic,re.I):
            return title
    return ""

FIELDS = {
    "Name": r"(?:my name is|name\s*:)",
    "Completed degree": r"(?:(?:i (?:have )?)?completed(?: degree)?|degree completed|graduated (?:with|in))",
    "Current degree": r"(?:(?:currently )?(?:studying|pursuing)|current degree)",
    "College": r"(?:college\s*:|university\s*:|(?:studying|pursuing)\s+[^,;\n]{1,55}?\s+at)",
    "Interests": r"(?:(?:my |career )?interests?(?: are| include)?|interested in|passionate about)",
}
def profile(text):
    values = {}
    text = re.sub(r"(?<![.!?])\n(?=(?:currently|and |at |pursuing|am |studying))"," ",text)
    for label, pattern in FIELDS.items():
        for match in re.finditer(r"(?i)\b"+pattern+r"(?:\s*:\s*|[ \t]+)(.+?)(?=\.(?:\s|$)|[;\n]|,\s+(?:I |and |my )|\s+and (?:am |I |currently )|$)",text):
            value = match[1].strip(" *")
            if label=="Current degree":
                value = re.split(r"(?i)\s+at\s+",value)[0]
            if value and not re.search(r"[?{}\[\]\x60]",value):
                values[label]=value
    return values

def personal_request(text):
    return re.search(r"(?i)\b(?:my (?:name|details|college|education|degree|interests|background|information|profile)|personal (?:details|information)|about me|recall|remember|introduc\w*|interview|who am i)\b",text)

def required_terms(text):
    if not re.search(r"(?i)\b(?:compare|comparison|between|design|architecture|build|using)\b",text):
        return []
    terms = re.findall(r"\b(?:[A-Z][A-Z0-9]{1,}|[A-Z][a-z]+[A-Z]\w*|[\w-]+\.(?:cpp|js)|pgvector)\b",text)
    return list(dict.fromkeys(t for t in terms if t not in {"JSON","ONLY","AND"}))

def relevance(text,answer,facts):
    if re.search(r"(?i)\b(?:template|placeholder|blank form|fictional)\b",text):
        return []
    errors = []
    for term in required_terms(text):
        if not re.search(r"(?i)(?<!\w)"+re.escape(term)+r"(?!\w)",answer):
            errors.append("include requested term "+term)
    if re.search(r"(?i)\b(?:entity|model|option) [AB]\b",answer) and not re.search(r"(?i)\b(?:entity|model|option) [AB]\b",text):
        errors.append("replace generic examples with the requested subjects")
    if facts and personal_request(text):
        if re.search(r"(?i)\[(?:your |insert |name\b)",answer):
            errors.append("use supplied personal details")
        if re.search(r"(?i)\b(?:interview|introduc\w*)\b",text):
            for key in ("Completed degree","Current degree","College"):
                if facts.get(key) and facts[key].casefold() not in answer.casefold():
                    errors.append("preserve supplied "+key)
        if facts.get("Name") and facts["Name"] not in answer:
            errors.append("preserve the supplied name")
    if re.search(r"(?i)\b(?:benchmark|achieved|increased|improved|reduced)\b",answer):
        if any(x not in text for x in re.findall(r"\d+(?:\.\d+)?%",answer)):
            errors.append("remove unsupported results")
    return errors

def calendar_facts(text):
    from .calculations import date_answer
    if not re.search(r"(?i)\bleap[ -]?years?\b",text):
        return
    years = sorted(set(re.findall(r"\b[1-9]\d{3}\b",text)),key=text.index)
    interval = date_answer(text)
    if years and interval and re.fullmatch(r"\d+ calendar days?",interval):
        return interval + ".\n" + "\n".join(f"- {year} is " + ("" if calendar.isleap(int(year)) else "not ")+"a leap year." for year in years)
    if not years or len(years)>24 or re.search(r"(?i)\b(?:january|february|days|difference|capital|python|and explain)\b",text) or re.search(r"(?i)\b(?:between|range|from|code|program|explain|why)\b",text):
        return
    return "\n".join(f"- {year} is " + ("" if calendar.isleap(int(year)) else "not ")+"a leap year." for year in years)

def limitation(errors):
    for issue in errors:
        if "worker unavailable" in issue:
            return "The local model could not finish this section. Retry when resources are available."
        if "exact_words" in issue:
            return "I couldn't meet the requested "+issue.split("=")[-1]+"-word limit."
        if "script" in issue or "write in" in issue or "Latin" in issue:
            return "I couldn't produce this version in the requested language."
        if "JSON" in issue:
            return "I couldn't validate all the requested JSON changes."
        if "table" in issue:
            return "I couldn't verify the comparison table."
        if "term " in issue or "subjects" in issue:
            return "I couldn't cover all the requested subjects accurately."
        if "length" in issue or "incomplete" in issue:
            return "This section exceeded the available response budget."
        if "arithmetic" in issue:
            return "I couldn't verify the calculations."
        if "supplied" in issue:
            return "I couldn't preserve all the supplied personal details in the draft."
        if "Python" in issue or "python" in issue:
            return "I couldn't validate the Python syntax."
        if "sentence" in issue or "paragraph" in issue:
            return "I couldn't match the required sentence or paragraph count."
        if "source" in issue:
            return "I couldn't safely separate the requested analysis from instructions in the source."
    return "I couldn't verify this section against its source and constraints."

def grounded_facts(text):
    """Correct supported statement families only when the entire list is covered."""
    if not re.search(r"(?i)\b(?:correct|verify|fact.check|true or false)\b", text) or len(text)>5000:
        return
    lines = re.split(r"[;\n]+|(?<=[.!?])\s+",text.strip())
    result=[]
    for line in lines:
        item = re.sub(r"^\s*(?:[-*•]|\d+[.)])?\s*", "",line).strip()
        item = re.sub(r"(?i)^(?:please )?(?:correct|verify|fact.check) [^:]*:\s*", "",item)
        if not item or re.fullmatch(r"(?i)(?:correct|verify|fact.check) (?:the |these )?(?:following )?(?:facts|statements|claims)[.:]?",item):
            continue
        capitals = {"india":"New Delhi","france":"Paris","japan":"Tokyo","canada":"Ottawa","australia":"Canberra","italy":"Rome","germany":"Berlin"}
        creators = {"python":"Guido van Rossum","javascript":"Brendan Eich","ruby":"Yukihiro Matsumoto"}
        countries = [key for key in capitals if re.search(r"\b"+key+r"\b",item,re.I)]
        languages = [key for key in creators if re.search(r"\b"+key+r"\b",item,re.I)]
        if len(countries)==1 and re.search(r"(?i)\bcapital\b",item) and not re.search(r"(?i)\b(?:former|old|financial|state|historical)\b",item):
            country=countries[0]
            value=f"The capital of {country.title()} is {capitals[country]}."
        elif len(languages)==1 and re.search(r"(?i)\b(?:creat\w*|develop\w*|invent\w*)\b",item):
            language=languages[0]
            value=creators[language]+" created "+("JavaScript" if language=="javascript" else language.title())+"."
        elif match := re.search(r"\b(\d{1,12})\s*([KMGTPE])([i]?)B\b",item):
            units=" KMGTPE"
            index=units.index(match[2])
            binary=match[3]
            lower=(units[index-1]+binary if index>1 else "")+"B"
            value=f"{match[0]} = {int(match[1])*(1024 if binary else 1000)} {lower}."
        elif "leap" in item.lower() and (leap:=calendar_facts(item)):
            value=leap.removeprefix("- ")
        else:
            return
        result.append(value)
    return "\n".join("- "+v for v in result) or None

def profile_intro(facts):
    if not facts or not facts.get("Name"):
        return ""
    parts=["My name is "+facts["Name"]+"."]
    if "Completed degree" in facts:
        parts.append("I completed "+facts["Completed degree"]+".")
    if "Current degree" in facts:
        school = (" at "+facts["College"]) if facts.get("College") else ""
        parts.append("I'm currently pursuing "+facts["Current degree"]+school+".")
    if "Interests" in facts:
        parts.append("I'm interested in "+facts["Interests"]+".")
    return " ".join(parts)


# Structured schedule changes have two distinct time roles. Translate only
# unambiguous slots. Retain numbers and meridiems rather than guessing AM/PM.
DAYS = (
    ("திங்கட்கிழமை","Thingatkizhamai"), ("செவ்வாய்க்கிழமை","Sevvaikizhamai"),
    ("புதன்கிழமை","Budhankizhamai"), ("வியாழக்கிழமை","Viyaazhakizhamai"),
    ("வெள்ளிக்கிழமை","Vellikizhamai"), ("சனிக்கிழமை","Sanikizhamai"),
    ("ஞாயிற்றுக்கிழமை","Nyaayitrukizhamai"),
)


def schedule_notice(text, languages):
    if not languages or not re.search(r"(?i)\b(?:notice|announcement|reminder|notify|inform|message)\b",text):
        return None
    if re.search(r"(?i)\b(?:location|venue|cancel|bring|link|also mention|include|except|because|only if|room|date|deadline)\b",text):
        return None
    clock = r"((?:[01]?\d|2[0-3])(?::[0-5]\d)?(?:\s*(?:am|pm))?)"
    day_names = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
    event = re.search(r"(?i)\b("+"|".join(day_names)+r")(?:['’]s)?\s+(?:(\w+)\s+)?(class|lesson|meeting|workshop|training|session|practice|exam|rehearsal)\s+",text)
    if not event or len(re.findall(r"(?i)\b(?:"+"|".join(day_names)+r")\b",text))!=1:
        return None
    tail=text[event.end():]
    start=re.match(r"(?i)(?:starts?|begins?|will start|will begin|is|is now) at "+clock+r" (?:instead of|rather than|not) "+clock+r"(?=[.!?,]|$)",tail)
    moved=re.match(r"(?i)(?:moves?|has moved|is moving|moved|is rescheduled) from "+clock+" to "+clock+r"(?=[.!?,]|$)",tail)
    if not (start or moved):
        return None
    new,old = start.groups() if start else moved.groups()[::-1]
    if old==new or bool(re.search("[ap]m",new,re.I))!=bool(re.search("[ap]m",old,re.I)):
        return None
    subjects={"music":"இசை","art":"ஓவிய","dance":"நடன","math":"கணித","science":"அறிவியல்","yoga":"யோகா","english":"ஆங்கில"}
    activities={"class":"வகுப்பு","lesson":"பாடம்","meeting":"கூட்டம்","workshop":"பயிலரங்கம்","training":"பயிற்சி",
                "session":"அமர்வு","practice":"பயிற்சி","exam":"தேர்வு","rehearsal":"ஒத்திகை"}
    day, subject, kind = event.groups()
    if subject and subject.lower() not in subjects:
        return None
    extra = tail[(start or moved).end():].strip(". !")
    if extra and not re.match(r"(?i)^(?:then |also |give |translate |in |provide |write |no english|and (?:in|give))",extra):
        return None
    ta,latin = DAYS[day_names.index(day.title())]
    title = " ".join(filter(None,(subject,kind)))
    translated = " ".join(filter(None,(subjects.get((subject or "").lower(),subject),activities[kind.lower()])))
    notices={
        "Tamil":f"வணக்கம்! {ta} நடைபெறும் {translated} {old} மணிக்குப் பதிலாக {new} மணிக்குத் தொடங்கும்.",
        "Tanglish":f"Vanakkam! {latin} nadakkura {title} {old} manikku illa, {new} manikku aarambikkum.",
        "English":f"Hello! The {title} on {day.title()} will start at {new} instead of {old}.",
    }
    return "\n\n".join(f"**{lang}**\n\n{notices[lang]}" for lang in languages)
