import logging
import time
import uuid
from typing import Any, List, Optional, Union

import pandas as pd
import psycopg
from fastembed import TextEmbedding
from pgvector import Vector
from pgvector.psycopg import register_vector

from config.settings import get_settings


class VectorStore:
    """Manages embeddings and search using plain PostgreSQL + pgvector.

    Supports three retrieval modes:
      - Vector (semantic) search: pgvector cosine distance over embeddings.
      - Keyword (full-text) search: PostgreSQL's built-in `tsvector`/`tsquery`.
      - Hybrid search: combines both rankings using Reciprocal Rank Fusion (RRF).

    Embeddings are generated locally with fastembed (ONNX runtime, open-source,
    no API key and no GPU/torch needed).
    """

    def __init__(self):
        """Initialize settings, the local embedding model, and the DB connection."""
        self.settings = get_settings()
        self.table_name = self.settings.vector_store.table_name
        self.embedding_dimensions = self.settings.embedding.embedding_dimensions

        logging.info(f"Loading local embedding model: {self.settings.embedding.model_name}")
        self.embedding_model = TextEmbedding(model_name=self.settings.embedding.model_name)

        self.service_url = self.settings.database.service_url

    def _get_connection(self) -> psycopg.Connection:
        """Open a new psycopg connection with the pgvector adapter registered."""
        conn = psycopg.connect(self.service_url, autocommit=True)
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        return conn

    def get_embedding(self, text: str) -> List[float]:
        """Generate an embedding for the given text using the local model.

        Args:
            text: The input text to generate an embedding for.

        Returns:
            A list of floats representing the embedding.
        """
        text = text.replace("\n", " ")
        start_time = time.time()
        # fastembed's .embed() returns a generator of numpy arrays, one per input text
        embedding = next(self.embedding_model.embed([text]))
        elapsed_time = time.time() - start_time
        logging.info(f"Embedding generated in {elapsed_time:.3f} seconds")
        return embedding.tolist()

    def create_tables(self) -> None:
        """Create the pgvector extension and the embeddings table if missing.

        Also adds a generated `tsvector` column (`content_tsv`) for full-text
        keyword search, kept automatically in sync with `content` by Postgres.
        """
        with self._get_connection() as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    id UUID PRIMARY KEY,
                    content TEXT NOT NULL,
                    category TEXT,
                    created_at TIMESTAMPTZ DEFAULT now(),
                    embedding VECTOR({self.embedding_dimensions}),
                    content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
                )
                """
            )
        logging.info(f"Table '{self.table_name}' is ready")

    def create_index(self) -> None:
        """Create indexes that speed up both search modes.

        - HNSW (Hierarchical Navigable Small World) on `embedding` for fast
          approximate-nearest-neighbor vector search (pgvector built-in).
        - GIN index on `content_tsv` for fast full-text keyword search.
        """
        with self._get_connection() as conn:
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS {self.table_name}_embedding_idx
                ON {self.table_name}
                USING hnsw (embedding vector_cosine_ops)
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS {self.table_name}_content_tsv_idx
                ON {self.table_name}
                USING gin (content_tsv)
                """
            )
        logging.info(f"HNSW + GIN indexes ready on '{self.table_name}'")

    def drop_index(self) -> None:
        """Drop the HNSW and GIN indexes."""
        with self._get_connection() as conn:
            conn.execute(f"DROP INDEX IF EXISTS {self.table_name}_embedding_idx")
            conn.execute(f"DROP INDEX IF EXISTS {self.table_name}_content_tsv_idx")
        logging.info(f"Dropped indexes on '{self.table_name}'")

    def upsert(self, df: pd.DataFrame) -> None:
        """Insert or update records in the database from a pandas DataFrame.

        Args:
            df: A DataFrame with columns: id, content, category, embedding.
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                for _, row in df.iterrows():
                    cur.execute(
                        f"""
                        INSERT INTO {self.table_name} (id, content, category, embedding)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (id) DO UPDATE SET
                            content = EXCLUDED.content,
                            category = EXCLUDED.category,
                            embedding = EXCLUDED.embedding
                        """,
                        (row["id"], row["content"], row["category"], Vector(row["embedding"])),
                    )
        logging.info(f"Inserted/updated {len(df)} records into {self.table_name}")

    # ------------------------------------------------------------------
    # Vector (semantic) search
    # ------------------------------------------------------------------
    def search(
        self,
        query_text: str,
        limit: int = 5,
        category_filter: Optional[str] = None,
        return_dataframe: bool = True,
    ) -> Union[List[Any], pd.DataFrame]:
        """Semantic search: find rows whose embedding is closest to the query's.

        Args:
            query_text: The input text to search for.
            limit: The maximum number of results to return.
            category_filter: Optional exact-match filter on the category column.
            return_dataframe: Whether to return results as a DataFrame (default: True).

        Returns:
            Either a list of rows or a pandas DataFrame containing the search results,
            each with columns/fields: id, content, category, created_at, distance.

        Note:
            Uses the `<=>` cosine-distance operator from pgvector. Lower distance
            means higher similarity (0 = identical, 2 = opposite).
        """
        query_embedding = self.get_embedding(query_text)

        start_time = time.time()
        sql = f"""
            SELECT id, content, category, created_at, embedding <=> %s AS distance
            FROM {self.table_name}
        """
        params: List[Any] = [Vector(query_embedding)]

        if category_filter:
            sql += " WHERE category = %s"
            params.append(category_filter)

        sql += " ORDER BY distance ASC LIMIT %s"
        params.append(limit)

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                columns = [desc[0] for desc in cur.description]
                results = cur.fetchall()

        elapsed_time = time.time() - start_time
        logging.info(f"Vector search completed in {elapsed_time:.3f} seconds")

        if return_dataframe:
            df = pd.DataFrame(results, columns=columns)
            df["id"] = df["id"].astype(str)
            return df
        return results

    # ------------------------------------------------------------------
    # Keyword (full-text) search
    # ------------------------------------------------------------------
    def keyword_search(
        self,
        query_text: str,
        limit: int = 5,
        category_filter: Optional[str] = None,
        return_dataframe: bool = True,
    ) -> Union[List[Any], pd.DataFrame]:
        """Keyword search using PostgreSQL's built-in full-text search.

        Ranks rows by `ts_rank`, which scores how well `content_tsv` matches
        the query terms (based on term frequency and proximity) - a classic
        BM25-style lexical/keyword ranking, unlike vector search which ranks
        by semantic meaning.

        Args:
            query_text: The input text to search for.
            limit: The maximum number of results to return.
            category_filter: Optional exact-match filter on the category column.
            return_dataframe: Whether to return results as a DataFrame (default: True).

        Returns:
            Either a list of rows or a pandas DataFrame containing the search results,
            each with columns/fields: id, content, category, created_at, rank.
            Higher rank means a better keyword match.
        """
        start_time = time.time()
        sql = f"""
            SELECT id, content, category, created_at,
                   ts_rank(content_tsv, query) AS rank
            FROM {self.table_name}, to_tsquery('english', %s) query
            WHERE content_tsv @@ query
        """
        # plainto_tsquery tolerates natural-language input (no special syntax needed)
        params: List[Any] = [self._to_tsquery_terms(query_text)]

        if category_filter:
            sql += " AND category = %s"
            params.append(category_filter)

        sql += " ORDER BY rank DESC LIMIT %s"
        params.append(limit)

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                columns = [desc[0] for desc in cur.description]
                results = cur.fetchall()

        elapsed_time = time.time() - start_time
        logging.info(f"Keyword search completed in {elapsed_time:.3f} seconds")

        if return_dataframe:
            df = pd.DataFrame(results, columns=columns)
            if not df.empty:
                df["id"] = df["id"].astype(str)
            return df
        return results

    @staticmethod
    def _to_tsquery_terms(query_text: str) -> str:
        """Convert free-form text into an OR-joined tsquery string.

        E.g. "shipping options" -> "shipping | options", so the keyword
        search matches rows containing *any* of the query words (broader
        recall), while ts_rank still favors rows matching more terms.
        """
        words = [w for w in query_text.strip().split() if w]
        return " | ".join(words) if words else query_text

    # ------------------------------------------------------------------
    # Hybrid search (vector + keyword, combined with RRF)
    # ------------------------------------------------------------------
    def hybrid_search(
        self,
        query_text: str,
        limit: int = 5,
        category_filter: Optional[str] = None,
        rrf_k: int = 60,
    ) -> pd.DataFrame:
        """Hybrid search: combine vector search and keyword search rankings.

        Both searches are run independently (each over-fetches `limit * 4`
        candidates), then their result lists are merged using **Reciprocal
        Rank Fusion (RRF)**:

            score(doc) = sum over each ranking of  1 / (rrf_k + rank_in_that_ranking)

        RRF only needs each method's *rank position* (not their raw
        distance/rank scores, which live on different scales and can't be
        compared directly). A document that ranks highly in both semantic
        and keyword search gets the highest combined score. This is the
        same technique used in Elasticsearch's and OpenSearch's hybrid
        search features.

        Args:
            query_text: The input text to search for.
            limit: The maximum number of fused results to return.
            category_filter: Optional exact-match filter on the category column.
            rrf_k: RRF smoothing constant (default 60, a common choice that
                prevents very low ranks from dominating the score).

        Returns:
            A pandas DataFrame with columns: id, content, category,
            vector_rank, keyword_rank, rrf_score - sorted by rrf_score desc.
        """
        start_time = time.time()
        fetch_n = max(limit * 4, 20)

        vector_df = self.search(
            query_text, limit=fetch_n, category_filter=category_filter
        )
        keyword_df = self.keyword_search(
            query_text, limit=fetch_n, category_filter=category_filter
        )

        scores: dict = {}
        docs: dict = {}

        for rank, row in enumerate(vector_df.itertuples(), start=1):
            scores[row.id] = scores.get(row.id, 0.0) + 1.0 / (rrf_k + rank)
            docs[row.id] = {
                "id": row.id,
                "content": row.content,
                "category": row.category,
                "vector_rank": rank,
                "keyword_rank": None,
            }

        for rank, row in enumerate(keyword_df.itertuples(), start=1):
            scores[row.id] = scores.get(row.id, 0.0) + 1.0 / (rrf_k + rank)
            if row.id in docs:
                docs[row.id]["keyword_rank"] = rank
            else:
                docs[row.id] = {
                    "id": row.id,
                    "content": row.content,
                    "category": row.category,
                    "vector_rank": None,
                    "keyword_rank": rank,
                }

        fused = [
            {**docs[doc_id], "rrf_score": score} for doc_id, score in scores.items()
        ]
        fused.sort(key=lambda r: r["rrf_score"], reverse=True)
        fused = fused[:limit]

        elapsed_time = time.time() - start_time
        logging.info(f"Hybrid search completed in {elapsed_time:.3f} seconds")

        return pd.DataFrame(
            fused,
            columns=["id", "content", "category", "vector_rank", "keyword_rank", "rrf_score"],
        )

    def delete(
        self,
        ids: Optional[List[str]] = None,
        category_filter: Optional[str] = None,
        delete_all: bool = False,
    ) -> None:
        """Delete records from the vector database.

        Args:
            ids: A list of record IDs to delete.
            category_filter: Delete all records matching this category.
            delete_all: If True, delete every row in the table.

        Raises:
            ValueError: If zero or more than one deletion criteria are provided.

        Examples:
            vector_store.delete(ids=["8ab544ae-766a-11ef-81cb-decf757b836d"])
            vector_store.delete(category_filter="Shipping")
            vector_store.delete(delete_all=True)
        """
        if sum(bool(x) for x in (ids, category_filter, delete_all)) != 1:
            raise ValueError(
                "Provide exactly one of: ids, category_filter, or delete_all"
            )

        with self._get_connection() as conn:
            if delete_all:
                conn.execute(f"DELETE FROM {self.table_name}")
                logging.info(f"Deleted all records from {self.table_name}")
            elif ids:
                conn.execute(
                    f"DELETE FROM {self.table_name} WHERE id = ANY(%s)",
                    ([uuid.UUID(i) for i in ids],),
                )
                logging.info(f"Deleted {len(ids)} records from {self.table_name}")
            elif category_filter:
                conn.execute(
                    f"DELETE FROM {self.table_name} WHERE category = %s",
                    (category_filter,),
                )
                logging.info(
                    f"Deleted records with category='{category_filter}' from {self.table_name}"
                )
