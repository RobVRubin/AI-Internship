"""Week 2 Streamlit UI: ingest documents and ask grounded questions against the live API.

FastAPI stays the source of truth; this page only calls it over HTTP.

Run (Windows PowerShell, from the week-1 folder):
  python -m streamlit run rag_page.py
"""

import json
from pathlib import Path

import httpx
import streamlit as st

DEFAULT_BASE_URL = "https://rob-ask-endpoint.onrender.com"
SAMPLE_DIR = Path(__file__).resolve().parent / "sample_docs"
TIMEOUT = 120.0  # Render's free plan can take ~1 minute to wake up


def post(base_url: str, path: str, payload: dict) -> tuple[int, dict | str]:
    try:
        response = httpx.post(f"{base_url.rstrip('/')}{path}", json=payload, timeout=TIMEOUT)
        try:
            return response.status_code, response.json()
        except json.JSONDecodeError:
            return response.status_code, response.text
    except httpx.ConnectError:
        return 0, {"error": f"Cannot reach {base_url}. Is the server running?"}
    except httpx.HTTPError as exc:
        return 0, {"error": str(exc)}


def curl(base_url: str, path: str, payload: dict) -> str:
    body = json.dumps(payload)
    if len(body) > 300:  # keep the copy-paste readable for long documents
        short = dict(payload)
        short["text"] = (payload.get("text") or "")[:120] + "..."
        body = json.dumps(short)
    return (
        f'curl -s -X POST {base_url.rstrip("/")}{path} '
        f"-H \"Content-Type: application/json\" -d '{body}'"
    )


def show_result(status: int, data) -> bool:
    if status:
        st.markdown(f"**HTTP {status}**")
    if status != 200:
        st.json(data)
        return False
    return True


st.set_page_config(page_title="Week 2 RAG", layout="wide")
st.title("Week 2: RAG on the Session 1 endpoint")
st.caption("Ingest documents, test retrieval on its own, then ask grounded questions with citations.")

base_url = st.sidebar.text_input("API base URL", DEFAULT_BASE_URL)
if st.sidebar.button("Check /health"):
    try:
        st.sidebar.json(httpx.get(f"{base_url.rstrip('/')}/health", timeout=TIMEOUT).json())
    except httpx.HTTPError as exc:
        st.sidebar.error(str(exc))
st.sidebar.markdown("Local server instead: `http://127.0.0.1:8000`")

ingest_tab, retrieve_tab, ask_tab = st.tabs(["1. Ingest", "2. Test retrieval", "3. Ask"])

# ------------------------------------------------------------------ ingest
with ingest_tab:
    st.subheader("POST /ingest")
    uploaded = st.file_uploader("Upload a .txt or .md file (optional)", type=["txt", "md"])
    default_text = uploaded.read().decode("utf-8", errors="replace") if uploaded else ""
    default_id = Path(uploaded.name).stem.replace(" ", "-") if uploaded else "handbook"

    document_id = st.text_input("document_id (letters, digits, - _ .)", default_id)
    text = st.text_area("Document text", default_text, height=260)
    col1, col2 = st.columns(2)
    chunk_size = col1.number_input("chunk_size (characters)", 100, 4000, 800, step=100)
    chunk_overlap = col2.number_input("chunk_overlap (characters)", 0, 1000, 120, step=20)

    payload = {
        "text": text,
        "document_id": document_id,
        "source": uploaded.name if uploaded else document_id,
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
    }
    st.code(curl(base_url, "/ingest", payload), language="bash")

    if st.button("Ingest", type="primary", disabled=not text.strip()):
        with st.spinner("Chunking, embedding, upserting..."):
            status, data = post(base_url, "/ingest", payload)
        if show_result(status, data):
            st.success(
                f"{data['chunks_ingested']} chunks stored in {data['vector_store']} "
                f"(cost ${data['cost_usd']:.6f})"
            )
            st.json(data)

    if SAMPLE_DIR.exists():
        st.divider()
        files = sorted(SAMPLE_DIR.glob("*.md"))
        st.markdown(f"**Sample corpus:** {', '.join(f.name for f in files)}")
        if st.button("Ingest all sample docs"):
            for f in files:
                status, data = post(
                    base_url,
                    "/ingest",
                    {"text": f.read_text(encoding="utf-8"), "document_id": f.stem, "source": f.name},
                )
                if status == 200:
                    st.write(f"{f.name}: {data['chunks_ingested']} chunks")
                else:
                    st.write(f"{f.name}: HTTP {status}")
                    st.json(data)

# ------------------------------------------------------------------ retrieve
with retrieve_tab:
    st.subheader("POST /retrieve (no LLM)")
    r_question = st.text_input("Question", "How many days can I work remotely each week?", key="rq")
    r_top_k = st.slider("top_k", 1, 10, 4, key="rk")
    r_payload = {"question": r_question, "top_k": r_top_k}
    st.code(curl(base_url, "/retrieve", r_payload), language="bash")
    if st.button("Retrieve", type="primary"):
        with st.spinner("Embedding the question and searching..."):
            status, data = post(base_url, "/retrieve", r_payload)
        if show_result(status, data):
            if not data["chunks"]:
                st.warning("No chunks stored yet. Ingest a document first.")
            for c in data["chunks"]:
                with st.expander(f"{c['chunk_id']}  score {c['score']:.3f}"):
                    st.write(c["text"])

# ------------------------------------------------------------------ ask
with ask_tab:
    st.subheader("POST /ask (retrieve, ground, cite, refuse)")
    examples = {
        "Answerable": "How many days can I work remotely each week?",
        "Should refuse": "What is the CEO's home address?",
    }
    pick = st.radio("Example", list(examples), horizontal=True)
    question = st.text_input("Question", examples[pick], key=f"aq_{pick}")
    col1, col2, col3 = st.columns(3)
    top_k = col1.slider("top_k", 1, 10, 4)
    model = col2.selectbox("model", ["gpt-4o", "gpt-4o-mini"])
    force_bad = col3.checkbox("force_bad (fake a bad citation on try 1)")

    a_payload = {"question": question, "top_k": top_k, "model": model}
    if force_bad:
        a_payload["force_bad"] = True
    st.code(curl(base_url, "/ask", a_payload), language="bash")

    if st.button("Ask", type="primary"):
        with st.spinner("Retrieving and generating..."):
            status, data = post(base_url, "/ask", a_payload)
        if show_result(status, data):
            answer = data["answer"]
            if answer["refused"]:
                st.warning(f"Refused: {answer['answer']}")
            else:
                st.success(answer["answer"])
                st.markdown("**Cited chunks:** " + ", ".join(f"`{c}`" for c in answer["cited_chunk_ids"]))
            st.caption(
                f"model {data['model']} · {data['tokens_used']} tokens · "
                f"{data['latency_ms']} ms · ${data['cost_usd']:.6f}"
            )
            cited = set(answer["cited_chunk_ids"])
            for c in data["sources"]:
                mark = "CITED · " if c["chunk_id"] in cited else ""
                with st.expander(f"{mark}{c['chunk_id']}  score {c['score']:.3f}"):
                    st.write(c["text"])
            with st.expander("Raw JSON"):
                st.json(data)
