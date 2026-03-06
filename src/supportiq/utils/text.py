import re
from dataclasses import dataclass
from hashlib import sha256


@dataclass(slots=True)
class Chunk:
    doc_id: str
    source: str
    chunk_id: str
    text: str


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", normalize_text(text))


def hash_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]
