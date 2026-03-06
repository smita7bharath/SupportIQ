# SupportIQ - Enterprise AI Support Copilot

SupportIQ is a retrieval-augmented support assistant that answers enterprise support questions from a local knowledge base using hybrid retrieval (BM25 + FAISS), applies safety and grounding checks before response delivery, and includes reproducible evaluation and load-testing utilities for engineering validation.

## Architecture Overview

![SupportIQ Architecture](docs/images/architecture-diagram.png)

SupportIQ pipeline at a glance:

- Ingests internal support docs and chunks them into retrieval-ready passages.
- Builds both BM25 and FAISS indexes, then merges results through hybrid retrieval.
- Optionally reranks candidates and applies safety + grounding checks before generation.
- Returns answers with citations and trace metadata via FastAPI and the web UI.

## Product Screenshot

Landing and results views:

![SupportIQ Landing - Query Configuration](docs/images/landing-query.png)
![SupportIQ Landing - Results Panel](docs/images/landing-results.png)

## Quickstart

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python scripts/build_index.py
python scripts/run_server.py
```

Test the API:

```bash
curl -s -X POST http://127.0.0.1:8000/answer \
  -H "Content-Type: application/json" \
  -d '{"query":"How do I reset MFA for an employee?","top_k":5,"use_reranker":true}'
```

Open the UI:

```text
http://127.0.0.1:8000/
```

## Offline Mode

SupportIQ runs without an OpenAI key.

- Embeddings use a local sentence-transformers model by default.
- Generation uses Ollama when available, otherwise an extractive fallback from retrieved chunks.
- Faithfulness evaluation uses model-based judging when available and a deterministic fallback otherwise.

Optional environment variables:
- `OPENAI_API_KEY`
- `OLLAMA_BASE_URL`, `OLLAMA_MODEL`
- `REDIS_URL`

## Evaluation

Run evaluation in one command:

```bash
python -m src.supportiq.eval.run_eval --top-k 5
```

Metrics:
- `Recall@k`: retrieval coverage, measuring whether relevant documents appear in the top-k results.
- `MRR`: ranking quality, rewarding higher placement of the first relevant result.
- `Faithfulness`: grounding verification score indicating whether generated responses are supported by retrieved evidence.

Report output:
- JSON report is written to `data/eval/report.json`.

Example console output:

```text
SupportIQ Evaluation
-------------------
Queries      : 5
Recall@5     : 0.8000
MRR          : 0.7000
Faithfulness : 0.9200
Saved report : data/eval/report.json
```

Retrieval-only mode:

```bash
python -m src.supportiq.eval.run_eval --top-k 5 --retrieval-only
```

## Load Testing

```bash
locust -f loadtest/locustfile.py --host=http://127.0.0.1:8000
```

Use the Locust web UI (default `http://localhost:8089`) to execute controlled concurrent `/answer` traffic.

## Verification

```bash
python scripts/verify.py
```

This runs linting, formatting checks, secret scanning, tests, index build, evaluation, and a short benchmark.

## Publishing Checklist

- Confirm `.env` is not committed.
- Confirm FAISS/index artifacts under `data/index/` are not committed.
- Run `python scripts/scan_secrets.py`.
- Run `python scripts/verify.py`.
- Confirm sample KB and evaluation fixtures are present in `data/sample_kb/` and `data/eval/queries.jsonl`.

## Demo Story (For Recruiters)

- **Problem:** Support teams lose time searching scattered internal docs.
- **Approach:** RAG assistant with hybrid retrieval, safety checks, and grounded citations.
- **Result:** Fast, auditable answers from your own enterprise knowledge base.
