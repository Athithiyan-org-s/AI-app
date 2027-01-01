"""Classify the outer request before authorizing an expensive media operation."""
import re
from difflib import get_close_matches


def media_intent(text):
    s = " ".join(text.lower().split()).strip(" ?!.")
    if not s or re.search(r"\b(?:don't|do not|never|without|instead of|avoid)\b", s):
        return "text"
    if re.search(r"\b(?:prompt|instructions?|tutorial|how to|code for|script to)\b", s):
        return "prompt"
    if re.match(r"(?:analy[sz]e|describe|inspect|review|explain)\b",s) and re.search(r"\b(?:this|attached|uploaded|previous|the) (?:image|photo|picture)\b",s):
        return "analysis"
    if re.match(r"(?:explain|how (?:do|does|can i)|describe how|why|summari[sz]e|translate|analy[sz]e|review)\b", s):
        return "text"
    words = s.split()
    visual = bool(re.search(r"\b(?:images?|pictures?|photos?|art|illustrations?|renders?|logos?|wallpapers?|diagrams?|mockups?|portraits?|icons?|drawings?|isometric|text-to-image)\b", s))
    mesh = re.search(r"\b(?:obj|stl|fbx|glb|gltf|meshes|mesh|3d (?:models?|assets?|files?|scenes?))\b", s)
    ability = any(w.startswith("capab") or get_close_matches(w, ["capability","capabilities"], cutoff=.85)
                  for w in words[:8])
    modal = re.match(r"(?:(?:can|could|would|will) you|are you able to)\s+", s)
    body = re.sub(r"^(?:please |for me,? )+", "", s[modal.end():] if modal else s)
    if mesh and re.search(r"\b(?:obj|stl|fbx|glb|gltf)\b",s) and re.match(r"(?:create|generate|export|build|make)\b",body):
        return "mesh"
    if mesh and (ability or re.match(r"(?:create|make|generate|build|export|render)\b", body)) and not visual:
        return "mesh"
    if re.search(r"\b(?:this|attached|my|uploaded|previous)\s+(?:picture|image|photo|document)\b",body) and re.match(r"(?:what|which|read|analy[sz]e|describe|inspect|compare|explain|identify)\b",body):
        return "analysis"
    if ability or modal or re.match(r"(?:what (?:kind|type|images|can)|do(?:es)? you (?:have|support|know))", s):
        specific = re.search(r"\b(?:of|showing|depicting|featuring|with|this|my|these|for me|about)\b", body)
        if ability or not modal or not specific:
            if modal and re.match(r"(?:create|make|generate|draw|paint|render) (?:an? )?(?:\w+ ){1,4}(?:portrait|logo|wallpaper)$",body):
                return "generate"
            if visual and not (modal and re.match(r"(draw|paint|illustrate) (?:an? |the )", body)):
                return "image_capability"
            if re.fullmatch(r"(?:write|generate|create|debug|explain|read) (?:python|python code|code|scripts?|javascript code)",body):
                return "code_capability"
            if re.search(r"\b(?:documents?|pdfs?)\b", s) and not specific and len(words)<=7:
                return "document_capability"
    if re.match(r"(?:download|save|show|open) (?:the |my |this |that |last |previous )*(?:image|picture|photo|it)$",body):
        return "download"
    if re.fullmatch(r"(?:regenerate(?: (?:it|the image|this image))?|(?:create|make|generate|draw) another (?:version|one|image|variation)|try another version)",body):
        return "regenerate"
    if re.match(r"(?:(?:edit|modify|adjust|use) (?:this|that|it|the|my|previous)|(?:change|replace|remove) (?:the |its )?background|make (?:it|this image|the image) (?:darker|brighter|lighter|more realistic|black and white))\b",body):
        return "edit" if visual or re.search(r"\b(?:background|it|darker|brighter|lighter|realistic)\b",body) else "text"
    action = re.match(r"(generate|create|make|draw|paint|render|illustrate|design)\s+(?:me )?(.*)",body)
    if not action or re.search(r"\b(?:function|program|python|javascript|css|html|svg|essay|app|website|generator|algorithm|explanation|story)\b",body):
        return "text"
    if re.search(r"\b(?:bar\s*chart|line\s*chart|pie\s*chart|scatter\s*plot|histogram|financial\s*chart|area\s*chart|donut\s*chart|box\s*plot|heatmap|chart|graph|plot|visuali[sz]ation)\b", body):
        return "text"
    verb, subject = action.groups()
    if re.search(r"\b(?:of|showing|depicting|featuring)\s*$",subject):
        return "clarify"
    if verb=="draw" and re.match(r"(?:a )?(?:conclusion|comparison|distinction|parallel)",subject):
        return "text"
    if verb=="illustrate" and re.match(r"(?:how|why|the concept|the difference|with an example)", subject):
        return "text"
    if not visual and verb not in ("draw","paint","illustrate","render"):
        return "text"
    if re.fullmatch(r"(?:(?:an?|the|3d|2d|realistic) )*(?:image|picture|photo|render|illustration|logo|art)s?(?: for me)?",subject):
        return "clarify"
    return "generate"
