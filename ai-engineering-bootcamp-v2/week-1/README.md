# Week 1 — `/ask` Demo (5 stages), extended in Week 2 with RAG

> **Week 2 (RAG on your Session 1 endpoint)** is built into this same folder and the same
> Render service. Jump to [Week 2 — RAG](#week-2--rag-on-the-session-1-endpoint).

Build a typed LLM endpoint step by step. Each stage is a standalone FastAPI app you can run and compare.

## Setup

```bash
cp .env.example .env          # OPENAI_API_KEY=sk-...
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Demo stages

| Stage | File | What you learn |
|-------|------|----------------|
| 1 | `serve_stage1.py` | Bare `/ask` — string answer + `tokens_used` |
| 2 | `serve_stage2.py` | Structured output via Pydantic + `completions.parse` |
| 3 | `serve_stage3.py` | Validation guardrail + retry (`force_bad` demo knob) |
| 4 | `serve_stage4.py` | Per-request `model` override + `latency_ms` |
| 5 | `serve_stage5.py` / `main.py` | Full system + `cost_usd` readout |

Run one stage at a time (only one server on port 8000):

```bash
uvicorn serve_stage1:app --host 127.0.0.1 --port 8000 --reload
# or the full system:
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

## Streamlit demo runner

Interactive UI for all five stages:

```bash
streamlit run demo_page.py
```

Open http://localhost:8501. Set **API base URL** to `http://127.0.0.1:8000` and start the matching stage server in another terminal.

## Test with curl

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG in one sentence?"}'
```

Stage 5 example (model + cost):

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is chunking?", "model": "gpt-4o-mini"}'
```

## Smoke-test all stages

Requires `.venv` and a valid `OPENAI_API_KEY`:

```bash
python test_all_stages.py
```

## Project layout

```
week-1/
├── main.py              # Full system (stages 1–5 combined)
├── serve_stage1.py … serve_stage5.py
├── demo_page.py         # Streamlit test UI
├── test_all_stages.py   # Automated stage smoke tests
├── requirements.txt
├── .env.example
└── .gitignore
```


---

## Week 2 — RAG on the Session 1 endpoint

The Week 1 service now answers from your own documents. Same FastAPI app (`main.py`), same
Render service, three routes:

| Route | What it does |
|-------|--------------|
| `POST /ingest` | `text` + `document_id` → chunk with overlap → embed (`text-embedding-3-small`) → upsert with metadata. Re-ingesting a `document_id` replaces its old chunks. |
| `POST /retrieve` | Retrieval only, no LLM: question → top-k chunks with scores. Test this first. |
| `POST /ask` | Retrieve → grounding prompt (context only, cite chunk IDs, refuse when missing) → generate. Keeps `tokens_used`, `latency_ms`, `cost_usd`. `"use_rag": false` gives the Week 1 answer. |
| `GET /health` | Which vector store is in use and how many chunks it holds. |

Guardrails: the model must return a typed `RagAnswer` (`answer`, `cited_chunk_ids`, `refused`,
`confidence`); any citation of a chunk that was not retrieved fails validation and triggers one
retry (`"force_bad": true` fakes a bad citation to show this). If nothing relevant is stored, `/ask`
refuses without paying for a chat call.

**Vector store:** Pinecone when `PINECONE_API_KEY` is set (index `week2-rag`, created
automatically, serverless AWS us-east-1, 1536 dims, cosine). Without the key the service uses an
in-memory store, which is fine locally but is wiped whenever Render restarts.

### Files added in Week 2

```
rag.py               # chunking, embeddings, Pinecone + in-memory stores
rag_page.py          # Streamlit UI: ingest, test retrieval, ask
ingest_folder.py     # batch ingest a folder of .txt/.md files (add-on)
sample_docs/         # small fictional handbook corpus to ingest
curl_examples/       # JSON bodies for the live curl proofs
test_rag_offline.py  # tests with fake OpenAI + in-memory store, no keys needed
```

### Run locally (Windows PowerShell)

```powershell
cd C:\Users\rvrub\AI-Internship\ai-engineering-bootcamp-v2\week-1
git pull
python -m pip install -r requirements.txt
python -m pytest test_rag_offline.py -q          # offline tests, no keys needed
python -m uvicorn main:app --port 8000 --reload   # local API (uses .env)
python -m streamlit run rag_page.py               # UI; set API base URL in the sidebar
```

### Live proof with curl (Windows PowerShell)

Use `curl.exe` (not `curl`, which is an alias in PowerShell) and the JSON files in `curl_examples/`:

```powershell
$URL = "https://rob-ask-endpoint.onrender.com"
curl.exe -s -X POST "$URL/ingest"   -H "Content-Type: application/json" --data "@curl_examples/ingest.json"
python ingest_folder.py sample_docs $URL
curl.exe -s -X POST "$URL/retrieve" -H "Content-Type: application/json" --data "@curl_examples/retrieve.json"
curl.exe -s -X POST "$URL/ask"      -H "Content-Type: application/json" --data "@curl_examples/ask_answer.json"
curl.exe -s -X POST "$URL/ask"      -H "Content-Type: application/json" --data "@curl_examples/ask_refuse.json"
```

The first `/ask` should return an answer with `cited_chunk_ids`; the second should return
`"refused": true`. Submit the live URL privately in Maven only; never post it publicly.
