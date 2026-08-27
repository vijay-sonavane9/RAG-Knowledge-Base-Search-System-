import uuid

import pandas as pd
from database.vector_store import VectorStore

# Initialize VectorStore (loads the local embedding model)
vec = VectorStore()

# Read the CSV file
df = pd.read_csv("../data/faq_dataset.csv", sep=";")


# Prepare data for insertion
def prepare_record(row):
    """Prepare a single record for insertion into the vector store.

    Combines the question and answer into one text blob, generates a local
    embedding for it, and assigns a fresh UUID as the primary key.
    """
    content = f"Question: {row['question']}\nAnswer: {row['answer']}"
    embedding = vec.get_embedding(content)
    return pd.Series(
        {
            "id": str(uuid.uuid4()),
            "content": content,
            "category": row["category"],
            "embedding": embedding,
        }
    )


records_df = df.apply(prepare_record, axis=1)

# Create tables/index and insert data
vec.create_tables()
vec.create_index()  # HNSW index (pgvector, open-source)
vec.upsert(records_df)

print(f"Inserted {len(records_df)} records into the '{vec.table_name}' table.")
