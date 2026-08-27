# RAG with PostgreSQL, pgvector, Hybrid Search & Gemini

A simple, self-contained Retrieval-Augmented Generation (RAG) demo built on plain PostgreSQL + the open-source `pgvector` extension, local open-source embeddings, PostgreSQL full-text keyword search, hybrid search (Reciprocal Rank Fusion), and Google Gemini for answer generation.

This project is intentionally kept small and heavily commented so it's easy to explain end-to-end — useful for learning RAG concepts or for resume/interview prep. See `Project_Explanation.docx` for a full write-up (architecture, concepts, anticipated interview Q&A, resume bullet points) and `demo.ipynb` for a narrated, runnable walkthrough.

## What's inside

| Piece | Tool | Notes |
|---|---|---|
| Vector database | PostgreSQL 16 + `pgvector` (Docker, `pgvector/pgvector:pg16` image) | Plain Postgres — no TimescaleDB, no separate vector DB |
| Embeddings | `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim), CPU-only via ONNX Runtime | Free, local, no API key |
| Keyword search | PostgreSQL built-in full-text search (`tsvector`/`tsquery` + GIN index) | Free, no extra service |
| Hybrid search | Reciprocal Rank Fusion (RRF) merging vector + keyword rankings | Same technique used by Elasticsearch/OpenSearch hybrid search |
| LLM (generation) | Google Gemini (`gemini-2.5-flash`, free tier) | Only step that needs an API key |
| UI | Streamlit | Search-mode switch: hybrid / vector-only / keyword-only |

## Why RAG?

LLMs only know what they were trained on and can hallucinate on topics outside that knowledge. RAG retrieves relevant text from your own data at query time and feeds it into the LLM's prompt as context, so answers are grounded in real, up-to-date information instead of guesses.

## Why hybrid search?

- **Vector (semantic) search** finds text with similar *meaning*, even with completely different wording — but can miss exact keywords or rare terms.
- **Keyword (lexical) search** finds exact/stemmed word matches — precise, but blind to synonyms and paraphrases.
- **Hybrid search** runs both and merges the two ranked lists with RRF, getting the recall of semantic search and the precision of keyword search.

## Project structure

```
pgvectorscale-rag-solution/
├── app/
│   ├── config/settings.py        Gemini + embedding + DB settings (pydantic)
│   ├── database/vector_store.py  VectorStore: embeddings, vector/keyword/hybrid search
│   ├── services/llm_factory.py   Thin wrapper around the Gemini SDK
│   ├── services/synthesizer.py   Builds the RAG prompt, parses structured JSON reply
│   ├── streamlit_app.py          Minimal web UI with a search-mode switch
│   ├── insert_vectors.py         CLI: embed + insert the FAQ dataset
│   ├── similarity_search.py      CLI: ask sample questions end-to-end
│   └── example.env               Template for GEMINI_API_KEY / DATABASE_URL
├── docker/docker-compose.yml     Plain postgres + pgvector extension (Docker)
├── data/faq_dataset.csv          Sample e-commerce FAQ knowledge base
├── demo.ipynb                    Full, narrated, step-by-step notebook walkthrough
├── Project_Explanation.docx      Resume/interview-prep write-up of the whole project
└── requirements.txt
```

## Prerequisites

- Docker
- Python 3.10+
- A free Gemini API key: https://aistudio.google.com/app/apikey

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the database:
   ```bash
   cd docker
   docker compose up -d
   ```
   This runs PostgreSQL 16 with the `pgvector` extension pre-installed (via the official `pgvector/pgvector:pg16` image), listening on `localhost:5432` (user `postgres`, password `password`).
3. Configure your API key:
   ```bash
   cd app
   cp example.env .env
   # edit .env and set GEMINI_API_KEY=...
   ```
4. Ingest the sample FAQ dataset (embeds locally + inserts + builds indexes):
   ```bash
   python insert_vectors.py
   ```

## Usage

- **CLI demo:** `python similarity_search.py`
- **Web UI:** `streamlit run streamlit_app.py` (run from inside `app/`)
- **Notebook walkthrough:** open `demo.ipynb` at the project root — covers setup, embeddings, vector search, keyword search, hybrid search (with RRF explained step by step), and Gemini generation, all narrated for someone learning RAG for the first time.

Retrieval (vector, keyword, hybrid) works with **no API key** — only the final answer-generation step needs `GEMINI_API_KEY`.

## How search works

**Vector search** — cosine distance between the query embedding and each row's embedding, via pgvector's `<=>` operator, sped up with an HNSW index:
```sql
SELECT id, content, category, embedding <=> %s AS distance
FROM embeddings
ORDER BY distance ASC LIMIT %s;
```

**Keyword search** — PostgreSQL full-text search over a generated `tsvector` column, sped up with a GIN index:
```sql
SELECT id, content, category, ts_rank(content_tsv, query) AS rank
FROM embeddings, to_tsquery('english', 'shipping | options') query
WHERE content_tsv @@ query
ORDER BY rank DESC LIMIT %s;
```

**Hybrid search** — runs both, then fuses the two ranked lists using Reciprocal Rank Fusion:
```
score(doc) = sum over each method of  1 / (k + rank_in_that_method(doc))
```
RRF only needs each method's rank position (not the raw distance/rank scores, which live on incomparable scales), so it fairly combines semantic and lexical relevance into one ranking. See `VectorStore.hybrid_search()` in `app/database/vector_store.py` and section 7 of `demo.ipynb` for the full explanation.

## Cosine distance reference

pgvector's `<=>` operator returns cosine distance (`1 - cosine similarity`):

- `0` → identical vectors (most similar)
- `1` → orthogonal / unrelated vectors
- `2` → opposite vectors (most dissimilar)

Lower distance = higher similarity.

## Regenerating the Word doc

`Project_Explanation.docx` is generated by `generate_docx.py` (requires `python-docx`, already in `requirements.txt` — install with `pip install python-docx` if missing). Re-run it any time after editing the script:
```bash
python generate_docx.py
```
