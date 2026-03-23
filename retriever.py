# retrieval pipeline (hybrid + rerank)


from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder
from functools import lru_cache
from langchain_core.runnables import RunnableParallel

@lru_cache(maxsize=1)
def load_reranker():
    return CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')


def get_retriever(db, chunks):
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = 4

    vector = db.as_retriever(search_kwargs={"k": 4})

    return RunnableParallel({
        "bm25": bm25,
        "vector": vector
    })

def rerank(query, docs):
    if not docs:
        return []

    docs = docs[:10]

    reranker = load_reranker()

    pairs = [[query, d.page_content] for d in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:4]]

