import re
import sys
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

DB_DIR = "chroma_db"
COLLECTION = "space_docs"
TOP_K = 4          # chunks finally sent to the LLM
CANDIDATES = 20    # chunks each search method contributes
RRF_K = 60         # standard constant for rank fusion

_embedder = SentenceTransformer("all-MiniLM-L6-v2")
_reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
_collection = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)

# Load every stored chunk so the keyword index (BM25) can be built.
_data = _collection.get(include=["documents", "metadatas"])
_ids = _data["ids"]
_docs = _data["documents"]
_metas = _data["metadatas"]
_position = {chunk_id: i for i, chunk_id in enumerate(_ids)}


def tokenize(text):
    """Lowercase and split into plain words and numbers."""
    return re.findall(r"[a-z0-9]+", text.lower())


_bm25 = BM25Okapi([tokenize(d) for d in _docs])


def vector_search(question, n=CANDIDATES):
    """Search by meaning (same as Naive RAG). Returns chunk positions, best first."""
    emb = _embedder.encode([question]).tolist()
    result = _collection.query(query_embeddings=emb, n_results=n)
    return [_position[chunk_id] for chunk_id in result["ids"][0]]


def keyword_search(question, n=CANDIDATES):
    """Search by exact words (BM25). Returns chunk positions, best first."""
    scores = _bm25.get_scores(tokenize(question))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [i for i in ranked[:n] if scores[i] > 0]


def retrieve(question, k=TOP_K):
    """Hybrid retrieval: meaning search + keyword search, fused, then reranked."""
    vec = vector_search(question)
    kw = keyword_search(question)

    # Reciprocal rank fusion: reward chunks that rank high in either list.
    fused = {}
    for ranking in (vec, kw):
        for rank, i in enumerate(ranking, start=1):
            fused[i] = fused.get(i, 0) + 1 / (RRF_K + rank)
    candidates = sorted(fused, key=fused.get, reverse=True)[:CANDIDATES]

    # Rerank: a cross-encoder reads question + chunk together and scores them.
    scores = _reranker.predict([(question, _docs[i]) for i in candidates])
    best = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)[:k]

    hits = []
    for i, score in best:
        hits.append({
            "text": _docs[i],
            "source": _metas[i]["source"],
            "chunk": _metas[i]["chunk"],
            "score": float(score),
            "vector_rank": vec.index(i) + 1 if i in vec else None,
            "keyword_rank": kw.index(i) + 1 if i in kw else None,
        })
    return hits


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What was the name of the Apollo 11 lunar module?"
    print(f"Question: {question}\n")
    for rank, hit in enumerate(retrieve(question), start=1):
        print(f"#{rank}  rerank={hit['score']:.2f}  vector_rank={hit['vector_rank']}  "
              f"keyword_rank={hit['keyword_rank']}  source={hit['source']} (chunk {hit['chunk']})")
        print(hit["text"][:300].replace("\n", " ") + "...\n")