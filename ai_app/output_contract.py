"""Validate explicit JSON contracts before releasing a response."""
import json
import operator
import re
from .response_integrity import strict_json, json_answer

def require(condition):
    if not condition:
        raise ValueError("Output contract mismatch")

def matches(value, schema):
    if isinstance(schema,bool):
        require(schema)
        return
    require(isinstance(schema,dict) and set(schema) <= {
        "type","properties","required","additionalProperties","items","minItems","maxItems",
        "enum","uniqueItems","minimum","maximum","minLength","maxLength","const","description","title","$schema","oneOf","allOf","anyOf","not","contains","minContains","maxContains","prefixItems","minProperties","maxProperties","dependentRequired","exclusiveMinimum","exclusiveMaximum","multipleOf"})
    types = {"object":(dict,), "array":(list,), "string":(str,), "integer":(int,),
             "number":(int,float), "boolean":(bool,), "null":(type(None),)}
    def accepts(item, rule):
        try:
            matches(item,rule)
            return True
        except ValueError:
            return False
    for name in ("allOf","oneOf","anyOf"):
        if name in schema:
            passed=sum(accepts(value,s) for s in schema[name])
            require(passed==len(schema[name]) if name=="allOf" else passed==1 if name=="oneOf" else passed>0)
    if "not" in schema:
        require(not accepts(value,schema["not"]))
    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"],list) else [schema["type"]]
        require(any(type(value) in types[name] for name in names))
    for key in ("enum","const"):
        if key in schema:
            require(any(equal(value,v) for v in (schema[key] if key=="enum" else [schema[key]])))
    if isinstance(value,dict):
        require(schema.get("minProperties",0)<=len(value)<=schema.get("maxProperties",len(value)))
        for key,needs in schema.get("dependentRequired",{}).items():
            if key in value:
                require(set(needs)<=value.keys())
        require(set(schema.get("required",[])) <= value.keys())
        for k,v in value.items():
            matches(v,schema.get("properties",{}).get(k,schema.get("additionalProperties",True)))
    if isinstance(value,list):
        require(schema.get("minItems",0)<=len(value)<=schema.get("maxItems",len(value)))
        if schema.get("uniqueItems"):
            require(len({json.dumps(x,sort_keys=True) for x in value})==len(value))
        if "contains" in schema:
            hits=sum(accepts(item,schema["contains"]) for item in value)
            require(schema.get("minContains",1)<=hits<=schema.get("maxContains",len(value)))
        prefix=schema.get("prefixItems",[])
        for index,v in enumerate(value):
            matches(v,prefix[index] if index<len(prefix) else schema.get("items",True))
    if isinstance(value,str):
        require(schema.get("minLength",0)<=len(value)<=schema.get("maxLength",len(value)))
    if type(value) in (float,int):
        if "exclusiveMinimum" in schema: require(value>schema["exclusiveMinimum"])
        if "exclusiveMaximum" in schema: require(value<schema["exclusiveMaximum"])
        if "multipleOf" in schema:
            from fractions import Fraction
            divisor=Fraction(str(schema["multipleOf"]))
            require(divisor>0 and Fraction(str(value))%divisor==0)
        require(schema.get("minimum",value)<=value<=schema.get("maximum",value))

def equal(a,b):
    return json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True)

def labeled(prompt,label):
    hit = re.search(r"(?im)^\s*(?:json )?"+label+r"\s*:\s*(?:\x60{3}(?:json)?\s*)?(?=[{\[])",prompt)
    if hit:
        tail = prompt[hit.end():]
        _,end = json.JSONDecoder().raw_decode(tail)
        return strict_json(tail[:end])

def validate_document(prompt,text,source=None):
    try:
        raw = json_answer(text)
        result = strict_json(raw)
        schema = labeled(prompt,"schema")
        if schema is not None:
            matches(result,schema)
        rows = strict_json(source) if source else labeled(prompt,"(?:input|data|rows)")
        if isinstance(rows,list) and all(isinstance(r,dict) for r in rows):
            validate_rows(prompt,result,rows)
        return raw
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("Invalid output contract") from exc


def validate_rows(prompt,result,rows):
    # Exclude complete multiline data spans before interpreting operations.
    rules = prompt
    for label in ("input|rows|data","schema"):
        marker = re.search(r"(?im)^\s*(?:json )?(?:"+label+r")\s*:\s*(?:\x60{3}(?:json)?\s*)?(?=[{\[])",rules)
        if marker:
            _,size=json.JSONDecoder().raw_decode(rules[marker.end():])
            rules=rules[:marker.start()]+"\n"+rules[marker.end()+size:]
    ops = {"==":operator.eq,"=":operator.eq,">":operator.gt,"<":operator.lt,
           "!=":operator.ne,">=":operator.ge,"<=":operator.le}
    used = False
    for m in re.finditer(r'\b(?:where|filter(?: by)?|keep(?: only)?)\s+(\w+)\s*(>=|<=|==|!=|=|>|<)\s*("(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?|true|false|null)(?=[\s,.;]|$)',rules,re.I):
        key,op,literal = m.groups()
        value = strict_json(literal)
        rows = [row for row in rows if ops[op](row[key],value)]
        used = True
    sort = re.search(r"\bsort(?:ed)? by (\w+)(?: (descending|desc|ascending|asc))?",rules,re.I)
    if sort:
        rows = sorted(rows,key=lambda row:row[sort[1]],reverse=(sort[2] or "").lower().startswith("desc"))
        used = True
    group = re.search(r"\bgroup(?:ed)? by (\w+)",rules,re.I)
    if group:
        groups = {}
        for row in rows:
            groups.setdefault(str(row[group[1]]),[]).append(row)
        rows = groups
        used = True
    projection=re.search(r"(?im)^(?:select|keep|return) (?:only )?(?:fields|columns):?\s*([\w, ]+)[.]?$",rules)
    if projection and not group:
        keys=[k.strip() for k in projection[1].split(",")]
        rows=[{k:r[k] for k in keys} for r in rows]
        used=True
    if used:
        require(equal(rows,result))


def invoice_answer(prompt):
    """Transform one explicitly supplied product list. Keep unit prices separate from totals."""
    from decimal import Decimal, ROUND_HALF_UP
    marker = re.search(r"(?im)(?:^|:\s*)[ \t]*(?:\x60{3}json\s*)?(?=\{)", prompt)
    if not marker:
        # A list of labeled price/quantity rows has the same semantics as JSON input.
        row_pattern = re.compile(r"(?im)^[ \t]*[-*]?[ \t]*([\w][\w -]{0,60}):\s*([$₹£€]?)((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s+(?:qty|quantity)\s*:?\s*(\d{1,9})[.]?[ \t]*$")
        matches_ = list(row_pattern.finditer(prompt))
        if not matches_ or len({m[2] for m in matches_})!=1:
            return
        rows = [{"name":m[1].strip(),"price":m[3].replace(",",""),"quantity":int(m[4])} for m in matches_]
        for row in rows:
            if len(row["price"])>15:
                return
            row["price"]=float(row["price"]) if "." in row["price"] else int(row["price"])
        return invoice_answer(json.dumps({"products":rows})+"\n"+row_pattern.sub("",prompt))
    try:
        raw, size = json.JSONDecoder().raw_decode(prompt[marker.end():])
        if not isinstance(raw, dict):
            return
        keys = [k for k in ("products","items") if isinstance(raw.get(k), list)]
        if len(keys)!=1 or not raw[keys[0]]:
            return
        key = keys[0]
        strict_json(prompt[marker.end():marker.end()+size])
        rules = " ".join((prompt[:marker.start()]+" "+prompt[marker.end()+size:]).lower().split())
        if not re.search(r"(?:grand[ _]total|individual totals|line totals)",rules) or re.search(r"\b(tax|vat|shipping|sort|group|schema)\b", rules):
            return
        rules = re.sub(r"\bdiscount (?:of |by )?(\d+(?:\.\d+)?)\s*%",r"\1% discount",rules)
        rules = re.sub(r"\bquantity of ([\w -]+?) (to|by) (\d+)\b",r"\1 quantity \2 \3",rules)
        rates = re.findall(r"(\d+(?:\.\d+)?)%\s+(?:discount|off)",rules)
        if len(rates)>1 or ("discount" in rules and not rates):
            return
        rate = Decimal(rates[0] if rates else "0")
        require(0<=rate<=100)
        if rates and re.search(r"(?:discount|off) (?:to|on|for) (?!all\b|each\b|every\b|the remaining\b)",rules):
            return
        items, seen = [], set()
        changes = removals = 0
        grand = Decimal(0)
        def scalar(n):
            return int(n) if n==int(n) else float(n)
        for entry in raw[key]:
            name = entry["name"].lower()
            require(name and name not in seen)
            seen.add(name)
            pattern = r"\b"+re.escape(name)+r"\b"
            if re.search(r"\b(?:remove|delete|exclude)\s+(?:the )?"+pattern,rules):
                removals += 1
                continue
            qty = entry["quantity"]
            require(type(qty) is int and 0<=qty<=10**9)
            change = re.search(pattern+r"(?:'s)? quantity (to|by) (\d+)\b",rules)
            if change:
                qty = int(change[2]) if change[1]=="to" else qty+int(change[2])
                changes += 1
            double = re.search(r"\bdouble (?:the )?(?:quantity of )?"+pattern,rules)
            if double:
                require(not change)
                qty *= 2
                changes += 1
            price = Decimal(str(entry["price"]))
            require(0<=price<=10**12 and qty<=10**9)
            line = (price*qty*(100-rate)/100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            items.append({**entry, "quantity":qty, "discount_percent":scalar(rate), "total":scalar(line)})
            grand += line
        require(removals==len(re.findall(r"\b(?:remove|delete|exclude)\b",rules)))
        require(changes==len(re.findall(r"\b(?:quantity (?:to|by)|double)\b",rules)))
        require(not re.search(r"\b(?:decrease|halve|replace|add|filter|subtract|exclude all)\b", rules))
        result = {**raw, key:items, "grand_total":scalar(grand)}
        require(sum(Decimal(str(row["total"])) for row in items)==Decimal(str(result["grand_total"])))
        return validate_document(rules,json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    except (ValueError,ArithmeticError,TypeError,AttributeError,KeyError,RecursionError):
        return
