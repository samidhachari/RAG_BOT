# RAG BOT (Hybrid RAG Chatbot)

A Retrieval-Augmented Generation (RAG) chatbot that allows users to upload PDFs and ask questions.

## Features

* PDF Upload & Chunking
* Hybrid Retrieval (BM25 + Vector)
* Reranking (Cross Encoder)
* Fast Local Embeddings (HuggingFace)
* Source-based Filtering
* Chat UI (Streamlit)

## Tech Stack

* Streamlit
* LangChain
* Chroma DB
* HuggingFace Embeddings
* Mistral LLM

## ▶Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Environment Variables

Create `.env`:

```
MISTRAL_API_KEY=your_key_here
```

## Notes

* First run downloads embedding model (~90MB)
* DB is stored locally
