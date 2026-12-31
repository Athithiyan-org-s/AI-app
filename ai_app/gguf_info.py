"""Bounded GGUF header inspection. Never map model tensors or execute templates."""
import struct
from functools import lru_cache
from pathlib import Path


def inspect_gguf(path: Path) -> dict:
    try:
        stat = path.stat()
        return dict(_header(path, stat.st_size, stat.st_mtime_ns))
    except (OSError, ValueError, struct.error, OverflowError):
        return {"metadata_available": False}


@lru_cache(maxsize=8)
def _header(path, size, modified):
    with path.open("rb") as stream:
        def read(fmt):
            return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]

        def string(skip=False):
            length = read("Q")
            if length > 8_388_608 or stream.tell() + length > min(size, 64 << 20):
                raise ValueError
            if skip:
                stream.seek(length, 1)
                return
            return stream.read(length).decode("utf8", "replace")

        formats = {0:"B", 1:"b", 2:"H", 3:"h", 4:"I", 5:"i", 6:"f", 7:"?", 10:"Q", 11:"q", 12:"d"}
        if stream.read(4) != b"GGUF" or read("I") not in (2, 3):
            raise ValueError
        read("Q")
        count = read("Q")
        if count > 4096:
            raise ValueError
        info = {"metadata_available": True}
        for _ in range(count):
            key, kind = string(), read("I")
            if kind == 9:
                element, n = read("I"), read("Q")
                if n > 2_000_000:
                    raise ValueError
                if key == "tokenizer.ggml.tokens":
                    info["vocabulary_size"] = n
                if element == 8:
                    for _ in range(n):
                        string(skip=True)
                elif element in formats:
                    stream.seek(n * struct.calcsize("<" + formats[element]), 1)
                else:
                    raise ValueError
                continue
            if kind == 8:
                value = string()
            elif kind in formats:
                value = read(formats[kind])
            else:
                raise ValueError
            if key == "tokenizer.chat_template":
                info["chat_template_present"] = bool(value)
                info["tool_template_hint"] = "tools" in str(value)
            elif key.endswith(".context_length"):
                info["context_limit"] = value
            elif key in ("general.architecture", "general.file_type", "tokenizer.ggml.model",
                         "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
                         "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token"):
                info[key] = value
        return info
