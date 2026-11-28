# Hybrid RAG: Keyword + Vector Search with Reranking

A from-scratch implementation of **Hybrid RAG (Retrieval-Augmented Generation)** in Python. It answers questions about space exploration using 16 Wikipedia articles. It combines search by meaning (embeddings) with search by exact words (BM25), merges the results, and reranks them before the LLM answers.

Companion repository (Naive RAG): https://github.com/mahnoor-arch/rag-naive

## What is Hybrid RAG?

Naive RAG finds chunks by overall meaning only, so it can miss exact names, codes, and numbers. Hybrid RAG adds keyword search and a second look at the results:

1. **Vector search:** embed the question and find the chunks closest in meaning.
2. **Keyword search (BM25):** score chunks by the question's actual words, giving more weight to rare words.
3. **Fusion (Reciprocal Rank Fusion):** merge the two ranked lists so chunks ranked high by either method rise to the top.
4. **Reranking:** a cross-encoder model reads the question and each shortlisted chunk together and re-scores them.
5. **Generate:** send the final top-4 chunks and the question to an LLM, instructed to answer only from that context.

```mermaid
flowchart LR
    Q[Question] --> V[Vector search<br/>ChromaDB]
    Q --> K[Keyword search<br/>BM25]
    V -->|top 20| F[Rank fusion<br/>RRF]
    K -->|top 20| F
    F --> R[Cross-encoder<br/>reranker]
    R -->|top 4| P[Prompt builder]
    Q --> P
    P --> L[LLM]
    L --> A[Answer + sources]
```

## Document collection

The same 16 Wikipedia articles on space exploration used in the Naive RAG repository (Apollo 11 and 13, Sputnik 1, Yuri Gagarin, Voyager 1 and 2, Hubble, James Webb, ISS, Curiosity, Perseverance, Skylab, Mir, the Columbia and Challenger disasters, New Horizons). Chunking is identical (1000 characters, 200 overlap, 1273 chunks), so the two systems are compared on equal terms. Wikipedia text is licensed CC BY-SA.

## Tech stack

| Part | Tool |
|---|---|
| Language | Python 3.12 |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB (cosine similarity) |
| Keyword search | `rank_bm25` (BM25Okapi) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | `openai/gpt-oss-20b` via the Groq API (free tier) |
| Retrieval | 20 candidates per method, fused, reranked to the top 4 |

## Project structure

```
rag-hybrid/
├── data/                  # 16 Wikipedia articles (.txt)
├── src/
│   ├── download_docs.py   # downloads the articles
│   ├── ingest.py          # load, chunk, embed, store
│   ├── retrieve.py        # hybrid retrieval: vector + BM25 + fusion + rerank
│   ├── generate.py        # build the prompt, call the LLM
│   └── evaluate.py        # run all test questions
├── questions.txt          # 10 test questions
├── results_hybrid.md      # saved output of evaluate.py
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

Python 3.12 is recommended (newer versions may lack compatible packages for ChromaDB).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API key
cp .env.example .env               # then edit .env and paste your key
```

Get a free key at https://console.groq.com. Your `.env` should look like:

```
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

Model availability changes. If you get a "model not found" error, list the models your key can use and update `GROQ_MODEL`. Never commit `.env`; it is listed in `.gitignore`.

## How to run

```bash
python src/ingest.py               # 1. chunk, embed, and index (run once)
python src/retrieve.py "What was the name of the Apollo 11 lunar module?"   # 2. retrieval only
python src/generate.py "Why did the Challenger disaster happen?"            # 3. full pipeline
python src/evaluate.py             # 4. run all 10 questions -> results_hybrid.md
```

The first run downloads two small models (embedding and reranker). `retrieve.py` prints, for each result, its rerank score and its rank in the vector search and the keyword search. `generate.py` prints the full prompt sent to the LLM.

## Results

The same 10 questions were run on both systems, and answers were compared with the article text. Full output is in `results_hybrid.md`.

| # | Question | Naive | Hybrid |
|---|---|---|---|
| 1 | Why did the Challenger disaster happen? | Correct | Could not find |
| 2 | What did Voyager 1 discover about interstellar space? | Correct | Correct |
| 3 | What caused the Apollo 13 emergency? | Correct | Correct |
| 4 | What problem affected Hubble's early images? | Correct | Correct |
| 5 | Name of the Apollo 11 lunar module? | Could not find | Could not find |
| 6 | Name of the Apollo 13 lunar module? | Correct | Correct |
| 7 | Name of the Apollo 11 command module? | Could not find | Could not find |
| 8 | Who was the first human in space? | Correct | Correct |
| 9 | What is the James Webb Space Telescope designed to observe? | Correct | Correct |
| 10 | Which space station is jointly operated by several countries? | Correct | Correct |
| | **Total correct** | **8 / 10** | **7 / 10** |

Neither system gave a wrong answer. Both said "could not find" when the answer was not in the retrieved text, because the prompt tells the model to answer only from the context.

### What the comparison shows

- **Hybrid did not outperform Naive here.** The gap is one question out of ten, so with a test this small and a single run I do not claim either system is better overall.
- **Cleaner evidence in some cases.** For "Who was the first human in space?", the Gagarin article ranked 1st and 2nd in Hybrid but only 4th in Naive. For the Voyager 1 question, all four Hybrid chunks came from the Voyager 1 article.
- **A regression on the Challenger question.** In the Naive run, the chunk that states the cause (O-ring failure) was retrieved. In the Hybrid run it was not in the final top 4, so the model said it could not find the answer.
- **The Apollo 11 naming questions failed in both.** The sentence naming the modules (*"The LM was named Eagle... the CM was named Columbia"*) sits in a chunk about the mission insignia. The questions use the words "lunar module" and "command module" and do not contain "Eagle" or "Columbia", so neither meaning search nor keyword search favoured that chunk. Keyword search matches the words in the question, not the words in the answer.
- **Some off-topic chunks crept in.** Hybrid returned a Hubble chunk for a James Webb question and Mir chunks for a space station question, though both answers were still correct.

## Limitations

- **Hybrid search depends on the question's wording.** BM25 helps when the question contains the rare term that appears in the answer passage, and these test questions mostly did not.
- **Reranking can demote a useful chunk.** The cross-encoder is a general-purpose model, not tuned to this collection.
- **No query rewriting, no multi-step retrieval.** A rewritten or expanded query might find the Apollo 11 naming sentence.
- **Small evaluation.** Ten questions, one run each, checked by hand. LLM answers can vary between runs.
- **Rerank scores are not comparable to Naive's similarity scores.** They use different scales.
- **The whole index is loaded into memory** to build the BM25 index. This is fine at 1273 chunks but would not scale to millions.
- **Free-tier rate limits.** `generate.py` retries when the API says "slow down", so evaluation takes a few minutes.

## Credits

Document text from Wikipedia (CC BY-SA). Built with sentence-transformers, ChromaDB, rank_bm25, and the Groq API.