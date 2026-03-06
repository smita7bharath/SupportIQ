from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session", autouse=True)
def test_env() -> None:
    os.environ.setdefault("SUPPORTIQ_FAST_EMBEDDINGS", "true")
    os.environ.setdefault("ENABLE_RERANKER", "false")


@pytest.fixture(scope="session")
def ensure_index() -> None:
    required = [
        ROOT / "data/index/bm25.pkl",
        ROOT / "data/index/faiss.index",
        ROOT / "data/index/chunks_meta.json",
    ]
    if all(p.exists() for p in required):
        return
    subprocess.run(
        [sys.executable, "scripts/build_index.py"],
        cwd=ROOT,
        check=True,
        env={**os.environ, "SUPPORTIQ_FAST_EMBEDDINGS": "true", "ENABLE_RERANKER": "false"},
    )
