import json
from dataclasses import asdict
from pathlib import Path

from supportiq.ingest.chunking import build_chunks_for_file
from supportiq.utils.text import Chunk


def load_source_files(kb_path: Path) -> list[Path]:
    files = sorted(
        [p for p in kb_path.glob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md"}]
    )
    if not files:
        raise FileNotFoundError(f"No .txt or .md files found in {kb_path}")
    return files


def ingest_documents(kb_path: Path, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for i, file_path in enumerate(load_source_files(kb_path)):
        doc_id = f"doc_{i:03d}"
        chunks.extend(
            build_chunks_for_file(
                path=file_path,
                doc_id=doc_id,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return chunks


def save_chunks_jsonl(chunks: list[Chunk], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks_jsonl(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            chunks.append(Chunk(**data))
    return chunks
