import sys
import json
import math
import hashlib
import urllib.request
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "Index"
INDEX.mkdir(exist_ok=True)

MODEL = "nomic-embed-text:latest"
BASE = "http://127.0.0.1:11434"

def embed(texts, keep_alive="1m"):
    body = json.dumps({
        "model": MODEL,
        "input": texts,
        "truncate": False,
        "keep_alive": keep_alive
    }).encode("utf-8")

    request = urllib.request.Request(
        BASE + "/api/embed",
        data=body,
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request, timeout=300) as response:
        vectors = json.load(response)["embeddings"]

    if len(vectors) != len(texts):
        raise RuntimeError("Unexpected embedding count")

    return vectors

def similarity(a, b):
    dot = sum(x*y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
    return dot / norm if norm else 0.0

def create_index(path):
    records = []
    skipped = []

    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("Password-protected PDF")

        if len(doc) > 200:
            raise ValueError("PDF exceeds 200-page limit")

        for number, page in enumerate(doc, 1):
            text = page.get_text(sort=True).strip()

            if not text:
                skipped.append(number)
                continue

            for start in range(0, len(text), 750):
                chunk = text[start:start+900].strip()

                if chunk:
                    records.append({
                        "page": number,
                        "text": chunk
                    })

                if len(records) > 2000:
                    raise ValueError("Document exceeds chunk limit")

                if start + 900 >= len(text):
                    break

    if not records:
        raise ValueError(
            "No extractable text. Use TFM-PDF for scanned pages."
        )

    for start in range(0, len(records), 16):
        batch = records[start:start+16]

        vectors = embed([
            "search_document: " + row["text"]
            for row in batch
        ])

        for row, vector in zip(batch, vectors):
            row["vector"] = vector

    return {
        "records": records,
        "skipped_pages": skipped
    }

path = Path(sys.argv[1]).resolve()
question = sys.argv[2]
top = int(sys.argv[3])

if path.stat().st_size > 50 * 1024 * 1024:
    raise ValueError("PDF exceeds 50 MB limit")

with urllib.request.urlopen(BASE + "/api/tags", timeout=30) as response:
    models = json.load(response)["models"]

digest = next(
    m["digest"] for m in models
    if m["name"] == MODEL
)

key = hashlib.sha256(
    path.read_bytes() + digest.encode() + b"rag-v1"
).hexdigest()

cache = INDEX / (key + ".json")
cached = cache.exists()

if cached:
    data = json.loads(cache.read_text(encoding="utf-8"))
else:
    data = create_index(path)
    temp = cache.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False),
        encoding="utf-8"
    )
    temp.replace(cache)

query = embed(
    ["search_query: " + question],
    keep_alive="0"
)[0]

ranked = []

for row in data["records"]:
    ranked.append({
        "page": row["page"],
        "text": row["text"],
        "score": similarity(query, row["vector"])
    })

ranked.sort(key=lambda x: x["score"], reverse=True)

print(json.dumps({
    "document": path.name,
    "cached": cached,
    "chunks": len(data["records"]),
    "skipped_pages": data["skipped_pages"],
    "results": ranked[:top]
}, ensure_ascii=True))
