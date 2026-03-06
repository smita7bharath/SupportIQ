from pathlib import Path

from supportiq.utils.text import Chunk


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - chunk_overlap
    return chunks


def build_chunks_for_file(
    path: Path, doc_id: str, chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    chunk_texts = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [
        Chunk(doc_id=doc_id, source=path.name, chunk_id=f"{doc_id}_{idx}", text=chunk)
        for idx, chunk in enumerate(chunk_texts)
    ]
