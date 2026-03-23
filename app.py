# app.py (UPDATED - HYBRID + MEMORY + FILTER + STREAMING)

import streamlit as st
from dotenv import load_dotenv
import tempfile
import os
import shutil

from ingest import ingest_pdf
from llm import get_llm, get_prompt
from retriever import get_retriever, rerank
from config import *

# ---------------- ENV ----------------
load_dotenv()

if not os.getenv("MISTRAL_API_KEY"):
    st.error("Missing MISTRAL_API_KEY")
    st.stop()

# ---------------- PAGE ----------------
st.set_page_config(page_title="RAG BOT", page_icon="🤖", layout="wide")

# ---------------- UI ----------------
st.markdown("""
<style>
.stApp {background: linear-gradient(180deg,#f5f5f7 0%,#ffffff 100%);}
.header {text-align:center;padding:30px;}
.user-msg {background:#007AFF;color:white;padding:12px;border-radius:20px;margin-left:auto;max-width:70%;}
.bot-msg {background:#fff;border:1px solid #e5e5e5;padding:12px;border-radius:20px;max-width:70%;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="header">
<h1>RAG BOT</h1>
<p>Hybrid Retrieval • Reranking • AI Memory</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SESSION ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "db" not in st.session_state:
    st.session_state.db = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

# ---------------- SIDEBAR ----------------
with st.sidebar:
    uploaded = st.file_uploader("Upload PDF", type="pdf")

    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(uploaded.read())
            path = tmp.name

        try:
            db, chunks = ingest_pdf(path)

            # keep DB
            st.session_state.db = db

            # FIX: append chunks
            st.session_state.chunks.extend(chunks)

            # reset retriever (new data)
            st.session_state.retriever = None

            st.success("Uploaded & Indexed")

        except Exception as e:
            st.error(f"Upload Error: {e}")

    st.markdown("---")

    # RESET BUTTON
    if st.button("Reset Database"):
        shutil.rmtree(CHROMA_DB_DIR, ignore_errors=True)
        st.session_state.db = None
        st.session_state.chunks = []
        st.session_state.retriever = None
        st.success("Database cleared")

    # SHOW FILES
    sources = list(set([d.metadata.get("source") for d in st.session_state.chunks]))

    if sources:
        st.markdown("### Uploaded Files")
        for s in sources:
            st.write("•", s)

    # FILTER
    selected_doc = st.selectbox("Select Document", ["All"] + sources if sources else ["All"])

# ---------------- DEFAULT ----------------
if st.session_state.db is None:
    st.markdown("<div class='bot-msg'>Upload PDF to start</div>", unsafe_allow_html=True)

# ---------------- CHAT ----------------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"<div class='user-msg'>{msg['content']}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='bot-msg'>{msg['content']}</div>", unsafe_allow_html=True)

# ---------------- INPUT ----------------
query = st.chat_input("Ask anything...")

# ---------------- MAIN ----------------
if query:

    if st.session_state.db is None:
        st.warning("Upload PDF first")
        st.stop()

    st.markdown(f"<div class='user-msg'>{query}</div>", unsafe_allow_html=True)
    st.session_state.messages.append({"role": "user", "content": query})

    llm = get_llm()
    prompt = get_prompt()

    try:
        # CACHE retriever
        if st.session_state.retriever is None:
            st.session_state.retriever = get_retriever(
                st.session_state.db,
                st.session_state.chunks
            )

        with st.spinner("🤖 Thinking..."):

            results = st.session_state.retriever.invoke(query)

            docs = results["bm25"] + results["vector"]
            docs = list({d.page_content: d for d in docs}.values())

            docs = rerank(query, docs)

            # FILTER
            if selected_doc != "All":
                docs = [d for d in docs if d.metadata.get("source") == selected_doc]

            if not docs:
                st.warning("No relevant docs found")
                st.stop()

            context = "\n\n".join([d.page_content for d in docs])

            final_prompt = prompt.invoke({
                "context": context,
                "question": query
            })

            response = llm.invoke(final_prompt)

            answer = response.content if hasattr(response, "content") else str(response)

        st.markdown(f"<div class='bot-msg'>{answer}</div>", unsafe_allow_html=True)

        st.session_state.messages.append({"role": "assistant", "content": answer})

    except Exception as e:
        st.error("API/Network Error — Try again")
        st.error(str(e))