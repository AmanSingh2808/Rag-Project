# app.py
import os
import re
import json
import time
import csv
from datetime import datetime

import streamlit as st

# Langchain / loaders / embeddings / db (same libs you used)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate

# -------------------------
# Config / constants
# -------------------------
DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
ESCALATION_DIR = "escalations"
LOG_FILE = "logs.csv"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)
os.makedirs(ESCALATION_DIR, exist_ok=True)

# Thresholds (tune these on dev set)
LOW_CONFIDENCE = 0.30
CAUTION_CONFIDENCE = 0.45
TOP_K = 5

POLICY_TYPES = ["All", "Health", "Life", "Auto", "Home"]

# -------------------------
# Helpers
# -------------------------
def redact_pii(text: str) -> str:
    """Redact basic PII (emails, phone numbers, policy-like tokens)."""
    # Email
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[REDACTED_EMAIL]", text)
    # Phone numbers (simple patterns)
    text = re.sub(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\d{2,4}[-.\s]?){2,4}\d{2,4}\b", "[REDACTED_PHONE]", text)
    # Policy numbers (alphanumeric patterns like POL-1234567)
    text = re.sub(r"\bPOL[-\s]?\d{4,9}\b", "[REDACTED_POLICY]", text, flags=re.IGNORECASE)
    return text

def append_log(row: dict):
    header = ["timestamp", "query", "answer", "max_score", "top_sources", "feedback"]
    exists = os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def save_escalation(payload: dict):
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    fname = os.path.join(ESCALATION_DIR, f"escalation_{ts}.json")
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return fname

def build_rag_prompt(chunks_meta_text: list, question: str) -> str:
    """
    Build a strict prompt for RAG. `chunks_meta_text` is a list of dicts:
    [{'source':..., 'page':..., 'policy_type':..., 'text':...}, ...]
    """
    header = (
        "You are an insurance policy assistant. Use ONLY the information provided below in the CONTEXT to answer.\n"
        "If the answer is not present, respond exactly: \"I couldn’t find this in the PDF.\"\n"
        "If the question requires account verification, legal interpretation, or personal data, reply: "
        "\"This requires a human agent / account verification. Please escalate.\"\n"
        "Include a Source line in the format: Source: <filename> | page <n> | policy_type: <type>\n\n"
    )
    ctx_parts = []
    for i, c in enumerate(chunks_meta_text, 1):
        part = f"--- CHUNK {i} ---\nSource: {c.get('source','unknown')} | Page: {c.get('page','?')} | Policy-type: {c.get('policy_type','?')}\nText:\n{c.get('text','')}\n"
        ctx_parts.append(part)
    context = "\n".join(ctx_parts)
    template = f"{header}Context:\n{context}\n\nQuestion: {question}\nAnswer concise and cite the Source line."
    return template

# -------------------------
# Streamlit UI init
# -------------------------
st.set_page_config(page_title="Insurance Policy Chatbot", layout="wide")
st.title("🛡️ Insurance Policy Info Chatbot (PDF → RAG)")

if "history" not in st.session_state:
    st.session_state.history = []  # list of (role, text)

if "db" not in st.session_state:
    st.session_state.db = None

if "last_retrieved" not in st.session_state:
    st.session_state.last_retrieved = []

# -------------------------
# Sidebar: Admin / Upload
# -------------------------
st.sidebar.header("Admin / Upload")
with st.sidebar.form("upload_form"):
    uploaded_files = st.file_uploader("Upload PDFs (policy docs)", type=["pdf"], accept_multiple_files=True)
    policy_type = st.selectbox("Assign policy type to uploaded files", POLICY_TYPES[1:])  # default no 'All'
    effective_date = st.date_input("Effective date (optional)", value=None)
    submit_upload = st.form_submit_button("Upload & Index")

if submit_upload and uploaded_files:
    # Ingest PDFs, add metadata and index
    all_docs = []
    for uploaded_file in uploaded_files:
        fp = os.path.join(DATA_DIR, uploaded_file.name)
        with open(fp, "wb") as f:
            f.write(uploaded_file.read())
        loader = PyPDFLoader(fp)
        pages = loader.load()  # list of Document objects where each has .page_content and .metadata
        # attach metadata
        for p in pages:
            # attach source filename, page number (if available in metadata), policy type, effective date
            p.metadata = p.metadata or {}
            p.metadata["source"] = uploaded_file.name
            # Some loaders provide "page" or "page_number"; normalize to 'page'
            if "page" not in p.metadata and "page_number" in p.metadata:
                p.metadata["page"] = p.metadata.get("page_number")
            p.metadata["policy_type"] = policy_type
            p.metadata["effective_date"] = effective_date.isoformat() if effective_date else ""
            # Redact PII in page content before chunking
            p.page_content = redact_pii(p.page_content)
        all_docs.extend(pages)

    st.sidebar.success(f"Loaded {len(all_docs)} pages from {len(uploaded_files)} PDFs. Starting chunking & indexing...")

    # Chunking
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    chunks = splitter.split_documents(all_docs)  # preserves metadata on chunks (depends on splitter impl)

    # Ensure each chunk carries source/page/policy_type
    for ch in chunks:
        ch.metadata = ch.metadata or {}
        # If chunk doesn't have 'source' try to get from the parent page metadata
        if "source" not in ch.metadata:
            ch.metadata["source"] = ch.metadata.get("source", "unknown")
        if "policy_type" not in ch.metadata:
            ch.metadata["policy_type"] = policy_type
        # Redact PII again just in case
        ch.page_content = redact_pii(ch.page_content)

    # Create embeddings and Chroma DB
    st.sidebar.info("Creating embeddings... (this may take a moment)")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")  # adjust model name if needed
    db = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_DIR)
    db.persist()
    st.session_state.db = db
    st.sidebar.success("Indexing complete and saved to ChromaDB.")

# -------------------------
# Main chat area & controls
# -------------------------
col1, col2 = st.columns([3, 1])

with col2:
    st.markdown("### Quick actions")
    if st.button("How to file a claim"):
        st.session_state.history.append(("user", "How do I file a claim?"))
    if st.button("Coverage limits"):
        st.session_state.history.append(("user", "What are the coverage limits for my policy?"))
    st.markdown("---")
    st.markdown("### Options")
    selected_policy_filter = st.selectbox("Search in policy type (filter)", POLICY_TYPES)
    show_sources = st.checkbox("Show sources with answers", value=True)
    st.markdown("---")
    st.markdown("Admin tools")
    if st.button("Re-open admin folder"):
        st.write(f"Stored files: {os.listdir(DATA_DIR)}")

with col1:
    query = st.chat_input("Ask a question about the policies...")

    # If buttons triggered quick actions, set query from history
    if query is None and st.session_state.history and st.session_state.history[-1][0] == "user":
        # keep as-is (the quick-action buttons appended user entries)
        pass

    if query:
        st.session_state.history.append(("user", query))

    # If there's a user message to process (either a typed query or quick action)
    # find last user message not yet answered
    last_user_msg = None
    for r, t in reversed(st.session_state.history):
        if r == "user":
            last_user_msg = t
            break

    if last_user_msg and (len(st.session_state.history) == 0 or st.session_state.history[-1][0] != "assistant"):
        # handle query
        st.chat_message("user").markdown(last_user_msg)

        if st.session_state.db is None:
            st.chat_message("assistant").markdown("⚠️ Please upload policy PDFs via the Admin sidebar first.")
            st.session_state.history.append(("assistant", "Please upload PDFs first."))
        else:
            # Build retriever with filtering by policy_type if selected
            retriever = st.session_state.db.as_retriever(search_kwargs={"k": TOP_K})
            # If a policy filter is set (not "All"), apply metadata filter if supported; else re-rank after retrieval
            docs = retriever.get_relevant_documents(last_user_msg)

            # docs: list of Document objects with .page_content and .metadata
            if not docs or len(docs) == 0:
                st.chat_message("assistant").markdown("❌ I couldn't find anything about that in the uploaded PDFs.")
                st.session_state.history.append(("assistant", "No relevant information."))
            else:
                # compute a simple score from metadata if available (some vectorstores attach 'score' in metadata)
                scores = []
                for d in docs:
                    s = d.metadata.get("score") or d.metadata.get("similarity") or 0.0
                    # fallback: if vectorstore didn't set score, we don't have it; leave as 0.
                    scores.append(float(s))

                max_score = max(scores) if any(scores) else 0.0

                # If user chose a policy type, filter docs here
                if selected_policy_filter != "All":
                    docs = [d for d in docs if d.metadata.get("policy_type", "").lower() == selected_policy_filter.lower()]
                    if len(docs) == 0:
                        # fallback to previous behavior
                        st.chat_message("assistant").markdown("❌ No documents found for that policy type.")
                        st.session_state.history.append(("assistant", "No relevant documents for this policy type."))
                        # log and continue
                        append_log({
                            "timestamp": datetime.utcnow().isoformat(),
                            "query": last_user_msg,
                            "answer": "No docs for selected policy type",
                            "max_score": 0.0,
                            "top_sources": "",
                            "feedback": ""
                        })
                        st.stop()

                # If the retriever provides scores, use them for thresholds; else we run cautious path
                if max_score and max_score < LOW_CONFIDENCE:
                    st.chat_message("assistant").markdown(
                        "⚠️ I couldn't find reliable information in the uploaded PDFs. Would you like to escalate to a human agent?"
                    )
                    st.session_state.history.append(("assistant", "Low confidence — no reliable info found."))
                    append_log({
                        "timestamp": datetime.utcnow().isoformat(),
                        "query": last_user_msg,
                        "answer": "Low confidence/no result",
                        "max_score": max_score,
                        "top_sources": json.dumps([d.metadata.get("source") for d in docs]),
                        "feedback": ""
                    })
                else:
                    # Prepare top-K chunks with metadata for prompt
                    chunks_meta_text = []
                    for d in docs[:TOP_K]:
                        chunks_meta_text.append({
                            "source": d.metadata.get("source", "unknown"),
                            "page": d.metadata.get("page", "?"),
                            "policy_type": d.metadata.get("policy_type", "?"),
                            "text": d.page_content[:4000]  # truncate to avoid token explosion
                        })

                    prompt_text = build_rag_prompt(chunks_meta_text, last_user_msg)

                    # Create LLM and generate answer
                    llm = ChatOllama(model="llama3.1")  # change model name if necessary
                    prompt = ChatPromptTemplate.from_template("{text}")
                    chain = prompt | llm

                    with st.chat_message("assistant"):
                        with st.spinner("💭 Retrieving & generating answer..."):
                            # Using chain.invoke as in your baseline; if different API needed, adapt accordingly.
                            result = chain.invoke({"text": prompt_text})
                            answer_text = result.content if hasattr(result, "content") else str(result)

                            # Post-process: ensure retrieval-only behavior (double-check presence of "Source" line)
                            if "Source:" not in answer_text:
                                # force safe fallback
                                answer_text += "\n\nSource: " + ", ".join([f"{c['source']}|page {c['page']}" for c in chunks_meta_text])

                            # Show caution if score is low-but-not-zero
                            if max_score and max_score < CAUTION_CONFIDENCE:
                                answer_text = "⚠️ I am somewhat unsure about this answer. Please verify. \n\n" + answer_text

                            st.markdown(answer_text)
                            # show sources block optionally
                            if show_sources:
                                st.markdown("**Sources returned:**")
                                for d in docs[:TOP_K]:
                                    src = d.metadata.get("source", "unknown")
                                    page = d.metadata.get("page", "?")
                                    ptype = d.metadata.get("policy_type", "?")
                                    st.markdown(f"- {src} | page: {page} | policy_type: {ptype}")

                    # Save last retrieved docs for possible escalation or inspection
                    st.session_state.last_retrieved = docs[:TOP_K]
                    st.session_state.history.append(("assistant", answer_text))

                    # Logging
                    append_log({
                        "timestamp": datetime.utcnow().isoformat(),
                        "query": last_user_msg,
                        "answer": (answer_text[:4000] if answer_text else ""),
                        "max_score": max_score,
                        "top_sources": json.dumps([d.metadata.get("source") for d in docs[:TOP_K]]),
                        "feedback": ""
                    })

# -------------------------
# Display chat history (below)
# -------------------------
st.markdown("---")
st.markdown("### Conversation")
for role, msg in st.session_state.history:
    st.chat_message(role).markdown(msg)

# -------------------------
# Feedback and escalation UI
# -------------------------
st.markdown("---")
col_a, col_b, col_c = st.columns([1,1,4])
with col_a:
    if st.button("👍 Helpful"):
        # update last log entry feedback
        append_log({
            "timestamp": datetime.utcnow().isoformat(),
            "query": "",
            "answer": "",
            "max_score": "",
            "top_sources": "",
            "feedback": "up"
        })
        st.success("Thanks for the feedback!")
with col_b:
    if st.button("👎 Not helpful"):
        append_log({
            "timestamp": datetime.utcnow().isoformat(),
            "query": "",
            "answer": "",
            "max_score": "",
            "top_sources": "",
            "feedback": "down"
        })
        st.info("Thanks — we'll review this answer.")
with col_c:
    if st.button("Escalate to human"):
        # Prepare escalation payload
        payload = {
            "timestamp": datetime.utcnow().isoformat(),
            "transcript": st.session_state.history,
            "last_query": (st.session_state.history[-1][1] if st.session_state.history and st.session_state.history[-1][0]=="user" else ""),
            "retrieved_sources": [d.metadata for d in st.session_state.last_retrieved] if st.session_state.last_retrieved else [],
        }
        fname = save_escalation(payload)
        st.warning(f"Escalation created: {fname}")
        # Optionally add code to send an email/webhook here (configure via env vars)

# -------------------------
# Admin: show logs & escalation folder
# -------------------------
st.sidebar.markdown("---")
st.sidebar.markdown("### Logs & Escalations")
if st.sidebar.button("Show last 10 logs"):
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            st.sidebar.text(f.read().splitlines()[-10:])
    else:
        st.sidebar.info("No logs yet.")
if st.sidebar.button("Show escalations"):
    items = sorted(os.listdir(ESCALATION_DIR), reverse=True)
    st.sidebar.write(items[:10] if items else "No escalations yet.")
