from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from supportiq.llm.ollama_client import OllamaClient
from supportiq.llm.openai_client import OpenAIClient
from supportiq.logging import setup_logging
from supportiq.rag.pipeline import RagPipeline
from supportiq.retrieval.bm25 import BM25Index
from supportiq.retrieval.hybrid import HybridRetriever
from supportiq.retrieval.rerank import CrossEncoderReranker
from supportiq.retrieval.vector import Embedder, VectorIndex
from supportiq.settings import Settings, get_settings
from supportiq.utils.cache import get_cache


class AnswerRequest(BaseModel):
    query: str = Field(min_length=3, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranker: bool = True


class AppState:
    pipeline: RagPipeline
    settings: Settings


def _ensure_index_files(index_dir: Path) -> None:
    required = [
        index_dir / "bm25.pkl",
        index_dir / "faiss.index",
        index_dir / "chunks_meta.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise RuntimeError(
            f"Missing index artifacts: {missing}. Run `python scripts/build_index.py` first."
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    _ensure_index_files(settings.index_dir)

    cache = get_cache(settings.redis_url, settings.cache_ttl_seconds)
    embedder = Embedder(
        openai_api_key=settings.openai_api_key,
        openai_embed_model=settings.openai_embed_model,
        cache=cache,
        fast_embeddings=settings.supportiq_fast_embeddings,
    )
    bm25 = BM25Index.load(settings.index_dir / "bm25.pkl")
    vector = VectorIndex.load(
        settings.index_dir / "faiss.index",
        settings.index_dir / "chunks_meta.json",
        embedder=embedder,
    )
    retriever = HybridRetriever(bm25_index=bm25, vector_index=vector, cache=cache)
    reranker = CrossEncoderReranker() if settings.enable_reranker else None

    openai_client = (
        OpenAIClient(settings.openai_api_key, settings.openai_chat_model)
        if settings.openai_api_key
        else None
    )
    ollama_client = OllamaClient(settings.ollama_base_url, settings.ollama_model)

    app.state.state = AppState()
    app.state.state.settings = settings
    app.state.state.pipeline = RagPipeline(
        settings=settings,
        retriever=retriever,
        openai_client=openai_client,
        ollama_client=ollama_client,
        reranker=reranker,
    )
    yield


app = FastAPI(title="SupportIQ API", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def request_size_guard(request: Request, call_next):
    settings: Settings = get_settings()
    if request.method in {"POST", "PUT", "PATCH"}:
        body = await request.body()
        if len(body) > settings.max_request_bytes:
            return JSONResponse(status_code=413, content={"detail": "Request body too large"})
    return await call_next(request)


@app.get("/", response_class=HTMLResponse)
async def home() -> HTMLResponse:
    settings = get_settings()
    mode_label = "OpenAI Mode" if settings.openai_api_key else "Offline Mode"
    mode_classes = (
        "bg-emerald-50 text-emerald-700 ring-1 ring-inset ring-emerald-200"
        if settings.openai_api_key
        else "bg-slate-100 text-slate-700 ring-1 ring-inset ring-slate-300"
    )
    html = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SupportIQ</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="min-h-screen bg-slate-100 text-slate-900 antialiased">
  <main class="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
    <header class="mb-6 rounded-2xl border border-slate-200 bg-white px-6 py-5 shadow-sm">
      <div class="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <p class="text-xs font-semibold uppercase tracking-[0.16em] text-slate-500">Support Workspace</p>
          <h1 class="mt-1 text-3xl font-semibold tracking-tight text-slate-900">SupportIQ</h1>
          <p class="mt-1.5 text-sm text-slate-600">Enterprise AI Support Copilot</p>
        </div>
        <div class="flex items-center gap-2">
          <span class="inline-flex h-fit items-center rounded-full px-3 py-1 text-xs font-medium __MODE_CLASSES__">__MODE_LABEL__</span>
        </div>
      </div>
    </header>

    <div class="grid grid-cols-1 gap-6 xl:grid-cols-12">
      <section class="xl:col-span-4">
        <div class="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 class="text-sm font-semibold uppercase tracking-[0.14em] text-slate-500">Query Configuration</h2>
          <form id="queryForm" class="mt-5 space-y-5">
            <div>
              <label for="query" class="mb-2 block text-sm font-medium text-slate-700">Query</label>
              <textarea id="query" rows="9" placeholder="How do I reset MFA for an employee?" class="w-full rounded-xl border border-slate-300 bg-white px-3 py-2.5 text-sm leading-6 text-slate-900 shadow-sm outline-none placeholder:text-slate-400 focus:border-slate-400 focus:ring-2 focus:ring-slate-200"></textarea>
            </div>

            <div class="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label for="topk" class="mb-2 block text-sm font-medium text-slate-700">Top-k</label>
                <input id="topk" type="number" min="1" max="20" value="5" class="w-full rounded-xl border border-slate-300 bg-white px-3 py-2.5 text-sm text-slate-900 shadow-sm outline-none focus:border-slate-400 focus:ring-2 focus:ring-slate-200" />
              </div>
              <div>
                <label class="mb-2 block text-sm font-medium text-slate-700">Reranker</label>
                <button id="rerankerSwitch" type="button" class="group inline-flex h-10 w-24 items-center rounded-full border border-slate-300 bg-slate-100 px-1.5" aria-pressed="true">
                  <span id="rerankerKnob" class="h-7 w-7 rounded-full bg-slate-900 shadow-sm"></span>
                  <span id="rerankerLabel" class="ml-2 text-xs font-medium text-slate-700">On</span>
                </button>
                <input id="reranker" type="checkbox" class="hidden" checked />
              </div>
            </div>

            <button id="submitBtn" type="submit" class="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-slate-900 px-4 py-3 text-sm font-medium text-white shadow-sm disabled:cursor-not-allowed disabled:opacity-60">
              <svg id="loadingSpinner" class="hidden h-4 w-4 animate-spin text-white" viewBox="0 0 24 24" aria-hidden="true">
                <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
                <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"></path>
              </svg>
              <span id="submitText">Submit Query</span>
            </button>
          </form>
        </div>
      </section>

      <section class="xl:col-span-8">
        <div class="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <div class="flex items-center justify-between">
            <h2 class="text-sm font-semibold uppercase tracking-[0.14em] text-slate-500">Results</h2>
            <p class="text-xs text-slate-500">Response quality, retrieval evidence, and safety signals</p>
          </div>

          <div id="errorBox" class="mt-4 hidden rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700"></div>

          <article class="mt-4 rounded-xl border border-slate-200 bg-slate-50 p-5">
            <h3 class="text-sm font-semibold text-slate-700">Answer</h3>
            <p id="answerText" class="mt-2 whitespace-pre-wrap text-sm leading-7 text-slate-900">No response yet.</p>
          </article>

          <div class="mt-5 grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div class="rounded-xl border border-slate-200 p-4">
              <h3 class="text-sm font-semibold text-slate-700">Safety &amp; Quality Signals</h3>
              <div class="mt-3 space-y-2.5">
                <div class="flex items-center justify-between text-sm">
                  <span class="text-slate-600">Injection Check</span>
                  <span id="promptInjectionBadge" class="rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset">Not available</span>
                </div>
                <div class="flex items-center justify-between text-sm">
                  <span class="text-slate-600">Grounding Verified</span>
                  <span id="groundedBadge" class="rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset">Not available</span>
                </div>
                <div class="flex items-center justify-between text-sm">
                  <span class="text-slate-600">Faithfulness</span>
                  <span id="faithfulnessValue" class="font-semibold text-slate-800">0.0000</span>
                </div>
                <div class="flex items-center justify-between text-sm">
                  <span class="text-slate-600">Escalated</span>
                  <span id="escalatedBadge" class="rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset">Not available</span>
                </div>
              </div>
              <p class="mt-3 text-xs text-slate-500">
                Escalated responses occur when retrieval confidence or grounding is insufficient.
              </p>
            </div>

            <div class="rounded-xl border border-slate-200 p-4">
              <h3 class="text-sm font-semibold text-slate-700">Retrieval Confidence &amp; Latency</h3>
              <div class="mt-3">
                <div class="mb-2 flex items-center justify-between text-xs">
                  <span class="text-slate-600">Retrieval Confidence</span>
                  <span id="confidenceValue" class="font-semibold text-slate-800">0.0000</span>
                </div>
                <div class="h-2.5 w-full overflow-hidden rounded-full bg-slate-200">
                  <div id="confidenceBar" class="h-2.5 rounded-full bg-slate-900" style="width:0%"></div>
                </div>
              </div>
              <div class="mt-4 rounded-lg bg-slate-50 px-3 py-2 text-sm">
                <div class="flex items-center justify-between">
                  <span class="text-slate-600">Latency</span>
                  <span id="latencyValue" class="font-semibold text-slate-800">0.00 ms</span>
                </div>
              </div>
            </div>
          </div>

          <div class="mt-5 rounded-xl border border-slate-200 p-4">
            <h3 class="text-sm font-semibold text-slate-700">Citations</h3>
            <div id="citationsList" class="mt-3 space-y-2">
              <p class="text-sm text-slate-500">No citations yet.</p>
            </div>
          </div>

          <details class="mt-5 rounded-xl border border-slate-200 p-4">
            <summary class="cursor-pointer text-sm font-semibold text-slate-700">Retrieved Evidence</summary>
            <div id="retrievedEvidenceList" class="mt-3 space-y-2">
              <p class="text-sm text-slate-500">No retrieved evidence yet.</p>
            </div>
          </details>

          <details class="mt-4 rounded-xl border border-slate-200 p-4">
            <summary class="cursor-pointer text-sm font-semibold text-slate-700">Decision Trace</summary>
            <div id="decisionTraceList" class="mt-3 space-y-2">
              <p class="text-sm text-slate-500">No decision trace yet.</p>
            </div>
          </details>
        </div>
      </section>
    </div>

    <footer class="mt-8 text-center text-xs text-slate-500">
      Built with FastAPI, Hybrid Retrieval, and Safety Checks
    </footer>
  </main>

  <script>
    (function () {
      const queryForm = document.getElementById("queryForm");
      const queryEl = document.getElementById("query");
      const topKEl = document.getElementById("topk");
      const rerankerEl = document.getElementById("reranker");
      const rerankerSwitch = document.getElementById("rerankerSwitch");
      const rerankerKnob = document.getElementById("rerankerKnob");
      const rerankerLabel = document.getElementById("rerankerLabel");
      const submitBtn = document.getElementById("submitBtn");
      const submitText = document.getElementById("submitText");
      const spinner = document.getElementById("loadingSpinner");
      const errorBox = document.getElementById("errorBox");
      const answerText = document.getElementById("answerText");
      const promptInjectionBadge = document.getElementById("promptInjectionBadge");
      const groundedBadge = document.getElementById("groundedBadge");
      const escalatedBadge = document.getElementById("escalatedBadge");
      const faithfulnessValue = document.getElementById("faithfulnessValue");
      const confidenceValue = document.getElementById("confidenceValue");
      const confidenceBar = document.getElementById("confidenceBar");
      const latencyValue = document.getElementById("latencyValue");
      const citationsList = document.getElementById("citationsList");
      const retrievedEvidenceList = document.getElementById("retrievedEvidenceList");
      const decisionTraceList = document.getElementById("decisionTraceList");

      function safeText(value) {
        return String(value == null ? "" : value);
      }

      function showError(message) {
        errorBox.textContent = message;
        errorBox.classList.remove("hidden");
      }

      function hideError() {
        errorBox.textContent = "";
        errorBox.classList.add("hidden");
      }

      function setBusy(isBusy) {
        submitBtn.disabled = isBusy;
        spinner.classList.toggle("hidden", !isBusy);
        submitText.textContent = isBusy ? "Processing..." : "Submit Query";
      }

      function setBadge(el, ok, trueLabel, falseLabel) {
        const isPositive = Boolean(ok);
        el.textContent = isPositive ? trueLabel : falseLabel;
        el.className =
          "rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset " +
          (isPositive
            ? "bg-emerald-50 text-emerald-700 ring-emerald-200"
            : "bg-rose-50 text-rose-700 ring-rose-200");
      }

      function setEscalationBadge(el, escalated) {
        const isEscalated = Boolean(escalated);
        el.textContent = isEscalated ? "Yes" : "No";
        el.className =
          "rounded-full px-2.5 py-1 text-xs font-medium ring-1 ring-inset " +
          (isEscalated
            ? "bg-rose-50 text-rose-700 ring-rose-200"
            : "bg-emerald-50 text-emerald-700 ring-emerald-200");
      }

      function syncRerankerSwitch() {
        const enabled = rerankerEl.checked;
        rerankerLabel.textContent = enabled ? "On" : "Off";
        rerankerSwitch.setAttribute("aria-pressed", enabled ? "true" : "false");
        if (enabled) {
          rerankerSwitch.className =
            "group inline-flex h-10 w-24 items-center rounded-full border border-slate-300 bg-slate-100 px-1.5";
          rerankerKnob.className = "ml-0 h-7 w-7 rounded-full bg-slate-900 shadow-sm";
        } else {
          rerankerSwitch.className =
            "group inline-flex h-10 w-24 items-center rounded-full border border-slate-300 bg-white px-1.5";
          rerankerKnob.className = "ml-8 h-7 w-7 rounded-full bg-slate-500 shadow-sm";
        }
      }

      function renderCitations(citations) {
        citationsList.innerHTML = "";
        if (!Array.isArray(citations) || citations.length === 0) {
          const empty = document.createElement("p");
          empty.className = "text-sm text-slate-500";
          empty.textContent = "No citations returned.";
          citationsList.appendChild(empty);
          return;
        }

        citations.forEach((citation) => {
          const item = document.createElement("div");
          item.className = "rounded-xl border border-slate-200 bg-slate-50 px-3 py-3";
          const source = safeText(citation.source || "unknown");
          const chunkId = safeText(citation.chunk_id || "unknown");
          const score = Number(citation.score || 0).toFixed(4);
          const grid = document.createElement("div");
          grid.className = "grid grid-cols-1 gap-1 sm:grid-cols-3 sm:gap-3";

          const sourceWrap = document.createElement("div");
          const sourceLabel = document.createElement("span");
          sourceLabel.className = "text-xs uppercase tracking-wide text-slate-500";
          sourceLabel.textContent = "Source";
          const sourceValue = document.createElement("p");
          sourceValue.className = "text-sm text-slate-800";
          sourceValue.textContent = source;
          sourceWrap.appendChild(sourceLabel);
          sourceWrap.appendChild(sourceValue);

          const chunkWrap = document.createElement("div");
          const chunkLabel = document.createElement("span");
          chunkLabel.className = "text-xs uppercase tracking-wide text-slate-500";
          chunkLabel.textContent = "Chunk ID";
          const chunkValue = document.createElement("p");
          chunkValue.className = "font-mono text-sm text-slate-800";
          chunkValue.textContent = chunkId;
          chunkWrap.appendChild(chunkLabel);
          chunkWrap.appendChild(chunkValue);

          const scoreWrap = document.createElement("div");
          const scoreLabel = document.createElement("span");
          scoreLabel.className = "text-xs uppercase tracking-wide text-slate-500";
          scoreLabel.textContent = "Similarity";
          const scoreValue = document.createElement("p");
          scoreValue.className = "text-sm text-slate-800";
          scoreValue.textContent = score;
          scoreWrap.appendChild(scoreLabel);
          scoreWrap.appendChild(scoreValue);

          grid.appendChild(sourceWrap);
          grid.appendChild(chunkWrap);
          grid.appendChild(scoreWrap);
          item.appendChild(grid);
          citationsList.appendChild(item);
        });
      }

      function renderRetrievedEvidence(items) {
        retrievedEvidenceList.innerHTML = "";
        if (!Array.isArray(items) || items.length === 0) {
          const empty = document.createElement("p");
          empty.className = "text-sm text-slate-500";
          empty.textContent = "No retrieved evidence available.";
          retrievedEvidenceList.appendChild(empty);
          return;
        }

        items.slice(0, 3).forEach((item) => {
          const card = document.createElement("div");
          card.className = "rounded-xl border border-slate-200 bg-slate-50 px-3 py-3";

          const meta = document.createElement("div");
          meta.className = "mb-1.5 flex flex-wrap items-center gap-3 text-xs text-slate-600";
          const source = document.createElement("span");
          source.textContent = "Source: " + safeText(item.source || "unknown");
          const score = document.createElement("span");
          score.textContent = "Similarity: " + Number(item.similarity_score || 0).toFixed(4);
          meta.appendChild(source);
          meta.appendChild(score);

          const preview = document.createElement("p");
          preview.className = "text-sm leading-6 text-slate-800";
          const text = safeText(item.text_preview || "");
          preview.textContent = text.length > 300 ? text.slice(0, 300) + "..." : text;

          card.appendChild(meta);
          card.appendChild(preview);
          retrievedEvidenceList.appendChild(card);
        });
      }

      function renderDecisionTrace(trace) {
        decisionTraceList.innerHTML = "";
        if (!trace || typeof trace !== "object") {
          const empty = document.createElement("p");
          empty.className = "text-sm text-slate-500";
          empty.textContent = "No decision trace available.";
          decisionTraceList.appendChild(empty);
          return;
        }

        const entries = [
          ["Top similarity score", Number(trace.top_similarity_score || 0).toFixed(4)],
          ["Similarity threshold", Number(trace.similarity_threshold || 0).toFixed(4)],
          ["Escalation reason", safeText(trace.escalation_reason || "NONE")],
        ];

        if (trace.latency_breakdown_ms && typeof trace.latency_breakdown_ms === "object") {
          const l = trace.latency_breakdown_ms;
          entries.push([
            "Latency breakdown",
            "retrieval " +
              Number(l.retrieval || 0).toFixed(2) +
              " ms, generation " +
              Number(l.generation || 0).toFixed(2) +
              " ms, grounding " +
              Number(l.grounding || 0).toFixed(2) +
              " ms, pipeline " +
              Number(l.pipeline || 0).toFixed(2) +
              " ms",
          ]);
        }

        entries.forEach(([label, value]) => {
          const row = document.createElement("div");
          row.className = "flex items-start justify-between gap-4 rounded-lg bg-slate-50 px-3 py-2";
          const left = document.createElement("span");
          left.className = "text-xs uppercase tracking-wide text-slate-500";
          left.textContent = label;
          const right = document.createElement("span");
          right.className = "text-sm text-slate-800";
          right.textContent = value;
          row.appendChild(left);
          row.appendChild(right);
          decisionTraceList.appendChild(row);
        });
      }

      rerankerSwitch.addEventListener("click", function () {
        rerankerEl.checked = !rerankerEl.checked;
        syncRerankerSwitch();
      });
      syncRerankerSwitch();

      queryForm.addEventListener("submit", async function (event) {
        event.preventDefault();
        hideError();

        const query = queryEl.value.trim();
        const topKRaw = Number(topKEl.value);
        const topK = Number.isFinite(topKRaw) ? Math.min(20, Math.max(1, Math.floor(topKRaw))) : 5;
        topKEl.value = String(topK);

        if (!query) {
          showError("Please enter a query before submitting.");
          return;
        }

        setBusy(true);
        answerText.textContent = "Generating response...";
        renderCitations([]);
        renderRetrievedEvidence([]);
        renderDecisionTrace(null);

        try {
          const response = await fetch("/answer", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              query: query,
              top_k: topK,
              use_reranker: rerankerEl.checked,
            }),
          });

          let data = null;
          try {
            data = await response.json();
          } catch (jsonErr) {
            data = null;
          }

          if (!response.ok) {
            const detail = data && data.detail ? safeText(data.detail) : "Request failed";
            throw new Error(detail);
          }

          answerText.textContent = safeText(data.answer);
          renderCitations(data.citations);
          renderRetrievedEvidence(data.retrieved_evidence);
          renderDecisionTrace(data.decision_trace);

          const guardrails = data.guardrails || {};
          setBadge(promptInjectionBadge, !guardrails.prompt_injection, "Pass", "Flagged");
          setBadge(groundedBadge, Boolean(guardrails.grounded), "Verified", "Not verified");
          setEscalationBadge(escalatedBadge, Boolean(guardrails.escalated));
          faithfulnessValue.textContent = Number(guardrails.faithfulness || 0).toFixed(4);

          const confidence = Math.max(0, Math.min(1, Number(data.confidence || 0)));
          confidenceValue.textContent = confidence.toFixed(4);
          confidenceBar.style.width = (confidence * 100).toFixed(2) + "%";

          const latency = Number(data.latency_ms || 0);
          latencyValue.textContent = latency.toFixed(2) + " ms";
        } catch (err) {
          answerText.textContent = "No response yet.";
          showError(safeText(err && err.message ? err.message : err));
        } finally {
          setBusy(false);
        }
      });
    })();
  </script>
</body>
</html>
    """
    html = html.replace("__MODE_LABEL__", mode_label).replace("__MODE_CLASSES__", mode_classes)
    return HTMLResponse(html)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/answer")
async def answer(payload: AnswerRequest, request: Request) -> dict:
    state: AppState = request.app.state.state
    start = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            state.pipeline.answer(
                query=payload.query,
                top_k=payload.top_k,
                use_reranker=payload.use_reranker,
            ),
            timeout=state.settings.request_timeout_seconds,
        )
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Request timed out") from exc

    latency_ms = (time.perf_counter() - start) * 1000
    return {
        "answer": result.answer,
        "citations": result.citations,
        "retrieved_evidence": result.retrieved_evidence,
        "confidence": result.confidence,
        "guardrails": asdict(result.guardrails),
        "decision_trace": asdict(result.decision_trace),
        "latency_ms": round(latency_ms, 2),
    }
