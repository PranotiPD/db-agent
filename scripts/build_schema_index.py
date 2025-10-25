# scripts/build_schema_index.py
import json
import os
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# Load schema
with open("../schema_cache/schema.json", "r") as f:
    schema = json.load(f)

# Instantiate embedding model (small & local)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")  # fast, small

# Chroma client (local persistence)
client = chromadb.PersistentClient(path="../chroma_db")

# Create or get collection
collection_name = "db_schema_columns"
if collection_name in [c.name for c in client.list_collections()]:
    client.delete_collection(collection_name)

collection = client.create_collection(name=collection_name)

# Build items: one doc per column (with human-friendly text)
ids, metadatas, documents, embeddings = [], [], [], []
idx = 0
for table, cols in schema.items():
    for col_name, col_type in cols.items():
        # Build a human-friendly description: name, type, table
        doc_text = f"column: {col_name}; table: {table}; type: {col_type}; description: {col_name.replace('_', ' ')} in table {table}"
        ids.append(f"{table}.{col_name}")
        metadatas.append({"table": table, "column": col_name, "type": col_type})
        documents.append(doc_text)
        idx += 1

# compute embeddings in batch
vectors = embed_model.encode(documents, show_progress_bar=True, convert_to_numpy=True)

# Add to Chroma
collection.add(
    ids=ids,
    documents=documents,
    metadatas=metadatas,
    embeddings=vectors.tolist()
)

# persist
client.persist()
print(f"Indexed {len(ids)} columns into Chroma collection '{collection_name}'.")
