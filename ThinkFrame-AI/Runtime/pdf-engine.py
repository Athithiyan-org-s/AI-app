import sys
import json
import pymupdf

path = sys.argv[1]
number = int(sys.argv[2])
image_path = sys.argv[3]
force_visual = sys.argv[4] == "visual"
part = int(sys.argv[5])

with pymupdf.open(path) as doc:
    if doc.needs_pass:
        raise ValueError("Password-protected PDF")

    if not 1 <= number <= len(doc):
        raise ValueError("Invalid page number")

    page = doc[number - 1]
    text = page.get_text(sort=True).strip()

    visual = (
        force_visual
        or not text
        or bool(page.get_image_info())
        or bool(page.get_drawings())
    )

    result = {
        "page": number,
        "total_pages": len(doc)
    }

    if visual:
        scale = min(
            2.0,
            1600 / max(page.rect.width, page.rect.height)
        )

        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(scale, scale),
            alpha=False
        )

        pix.save(image_path)
        result["mode"] = "vision"
        result["image"] = image_path

    else:
        chunks = [
            text[i:i+1800]
            for i in range(0, len(text), 1800)
        ]

        if not 1 <= part <= len(chunks):
            raise ValueError("Invalid text part")

        result["mode"] = "text"
        result["text"] = chunks[part - 1]
        result["part"] = part
        result["total_parts"] = len(chunks)

    print(json.dumps(result, ensure_ascii=True))
