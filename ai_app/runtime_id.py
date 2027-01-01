"""Identity of the backend and its paired frontend at process startup."""
import hashlib
import sys
from pathlib import Path


def source_id(backend_only=False):
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256(str(root).casefold().encode())
    for directory, patterns in (("ai_app", ("**/*.py",)), ("web", ("*.html", "*.css", "*.js"))):
        if backend_only and directory == "web":
            continue
        for pattern in patterns:
            for file in sorted((root / directory).glob(pattern)):
                digest.update(file.relative_to(root).as_posix().encode())
                digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()[:24]


BACKEND_ID = source_id(True)
RUNTIME_ID = source_id()
if __name__ == "__main__":
    print(BACKEND_ID if "--backend" in sys.argv else RUNTIME_ID)


def backend_current():
    """Compare the imported code with disk on capability refresh, outside inference."""
    try:
        return BACKEND_ID == source_id(True)
    except OSError:
        return None
