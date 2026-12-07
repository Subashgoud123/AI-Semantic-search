### 1. Install Dependencies
# We need `sentence-transformers` for generating vector embeddings and `pandas` for handling relational tables.

# !pip install -q sentence-transformers pandas

### 2. Define Mock Database and Fetch Data
# Here we create a simulated relational database consisting of a main table and linked tables. We then merge/aggregate all linked data into a single descriptive text document per main record.

import pandas as pd

# Main Table: Records
main_records = pd.DataFrame([
    {"record_id": 101, "title": "SmartFit Watch X1", "category": "Wearables"},
    {"record_id": 102, "title": "EcoBreeze Air Purifier", "category": "Home Appliances"}
])

# Linked Table 1: Specifications
specifications = pd.DataFrame([
    {"record_id": 101, "feature": "Battery", "detail": "Up to 10 days of battery life, fast magnetic charging."},
    {"record_id": 101, "feature": "Waterproof", "detail": "IP68 water resistant up to 50 meters."},
    {"record_id": 102, "feature": "Filters", "detail": "True HEPA filter capturing 99.97% of airborne particles."},
    {"record_id": 102, "feature": "Coverage", "detail": "Cleans rooms up to 500 sq ft within 15 minutes."}
])

# Linked Table 2: User Reviews
reviews = pd.DataFrame([
    {"record_id": 101, "user": "Alice", "comment": "Great fitness tracker. The step counter and heart rate monitor are very accurate."},
    {"record_id": 102, "user": "Bob", "comment": "Very quiet operation. It helped significantly with my seasonal allergies."}
])

# Function to denormalize and aggregate all linked records
def fetch_and_consolidate_data(main_df, specs_df, reviews_df):
    consolidated_data = []

    for idx, row in main_df.iterrows():
        rec_id = row["record_id"]

        # Filter linked tables for this specific main record
        record_specs = specs_df[specs_df["record_id"] == rec_id]
        record_reviews = reviews_df[reviews_df["record_id"] == rec_id]

        # Build a comprehensive search document representing all data
        doc_parts = [
            f"Record Title: {row['title']}",
            f"Category: {row['category']}"
        ]

        # Add specifications
        if not record_specs.empty:
            specs_text = " ".join([f"{spec_row['feature']}: {spec_row['detail']}" for _, spec_row in record_specs.iterrows()])
            doc_parts.append(f"Specifications: {specs_text}")

        # Add reviews
        if not record_reviews.empty:
            reviews_text = " ".join([f"Review by {rev_row['user']}: {rev_row['comment']}" for _, rev_row in record_reviews.iterrows()])
            doc_parts.append(f"User Reviews: {reviews_text}")

        # Join into a single searchable text representation
        full_document = " | ".join(doc_parts)

        consolidated_data.append({
            "record_id": rec_id,
            "title": row["title"],
            "search_document": full_document,
            "original_record_metadata": row.to_dict()
        })

    return pd.DataFrame(consolidated_data)

search_db = fetch_and_consolidate_data(main_records, specifications, reviews)
print(search_db)

### 3. Build the Semantic Search Engine
# We will use `sentence-transformers` to embed the aggregated text records, calculate similarity with user queries, and return the matched record as a reference.

from sentence_transformers import SentenceTransformer, util
import torch

# Load a lightweight, high-performance semantic model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Encode all our consolidated database search documents
documents = search_db['search_document'].tolist()
document_embeddings = model.encode(documents, convert_to_tensor=True)

def semantic_search(query, top_k=1):
    # 1. Encode query
    query_embedding = model.encode(query, convert_to_tensor=True)

    # 2. Compute Cosine Similarities
    cos_scores = util.cos_sim(query_embedding, document_embeddings)[0]

    # 3. Find top results
    top_results = torch.topk(cos_scores, k=min(top_k, len(documents)))

    print(f"User Query: \"{query}\"\n" + "="*40 + "\n")

    for score, idx in zip(top_results[0], top_results[1]):
        matched_row = search_db.iloc[idx.item()]
        print(f"[Match Score: {score:.4f}]")
        print(f"Found Match Content:\n  {matched_row['search_document']}\n")
        print(f"Reference Record ID: {matched_row['record_id']}")
        print(f"Reference Metadata: {matched_row['original_record_metadata']}")
        print("-"*40)

### 4. Test Semantic Search
# Let's search for concepts like "swimming capability" (which matches waterproof spec) and "allergy relief" (which matches HEPA air filter review).

# Test query 1 (Targets the watch specifications)
semantic_search("Is this device waterproof or okay for swimming?", top_k=1)

print("\n\n")

# Test query 2 (Targets the air purifier reviews)
semantic_search("something to help with my dust allergy at home", top_k=1)

### 5. Architectural Options for Scaling with Free & Large-Scale Tools

# When scaling semantic search to millions of rows, you cannot keep embeddings in a basic Python list. You need to consider two aspects: **Embedding Models** and **Vector Databases**.

# Here are the best free, open-source, and scale-friendly options:

#### A. Embedding Models (Free & Open Source)
# Instead of paying for APIs (like OpenAI's embedding API), you can run state-of-the-art models for free:
# 1. **BGE Models (`BAAI/bge-large-en-v1.5`)**: Currently one of the top open-source embedding models on the Hugging Face MTEB leaderboard. Highly accurate for search retrieval.
# 2. **MiniLM (`all-MiniLM-L6-v2`)**: The lightweight model we used above. It is incredibly fast, has a low memory footprint, and works exceptionally well for millions of records if hardware is limited.
# 3. **Local Deployment**: You can host these models locally using libraries like Hugging Face `transformers` or run them locally in a production API using framework tools like **Ollama** or **vLLM**.

# ---

#### B. Databases for Large-Scale Vector Search (Free & Highly Scalable)
# For large-scale vector lookup, you should use a dedicated index. The following options are free, open-source, or have highly generous free cloud tiers:

# | Option | Type | Why use it? | Scalability |
# | :--- | :--- | :--- | :--- |
# | **FAISS (by Meta)** | Local Library | In-memory indexing. Excellent if you want a zero-cost local script. | Scales to millions on a single machine using HNSW indexes. |
# | **ChromaDB** | Local / Self-Hosted | Extremely simple setup. Great for Python developers looking to spin up a quick, free local vector database. | Good for medium-to-large local datasets. |
# | **Qdrant** | Open-Source DB | Has a generous free cloud tier (up to 1GB of data, ~tens of thousands of records) or can be run completely free in a Docker container. | Extremely fast (written in Rust), highly scalable horizontally. |
# | **Pinecone (Serverless)** | Cloud SaaS | Very popular serverless vector DB. They offer a generous free tier (no credit card required) that lets you run search pipelines. | Scales infinitely in the cloud. |
# | **PostgreSQL (`pgvector`)** | Relational + Vector | If you already use PostgreSQL, you can install the free `pgvector` extension. This lets you store your relational tables and their embeddings in the same database. | Highly scale-ready for production environments. |

### 6. Code Sample 1: Local Semantic Search using FAISS
# FAISS is a popular open-source library from Meta for rapid, local, and free vector similarity searches.
# !pip install -q faiss-cpu


import faiss
import numpy as np

# 1. Convert our previous PyTorch embeddings to a 32-bit float numpy array (required by FAISS)
embeddings_np = document_embeddings.cpu().numpy().astype('float32')
dimension = embeddings_np.shape[1]

# 2. Initialize a FAISS index (IndexFlatIP uses Inner Product/Cosine Similarity for normalized vectors)
# Note: model.encode normalized vectors by default if we want exact Cosine Similarity,
# but for simplicity, we use IndexFlatL2 (Euclidean Distance)
index = faiss.IndexFlatL2(dimension)
index.add(embeddings_np)

def faiss_search(query, top_k=1):
    # Encode query and convert to numpy
    query_vector = model.encode([query]).astype('float32')

    # Search the index
    distances, indices = index.search(query_vector, top_k)

    print(f"FAISS Search Query: \"{query}\"\n" + "="*40)
    for dist, idx in zip(distances[0], indices[0]):
        matched_row = search_db.iloc[idx]
        print(f"[Distance: {dist:.4f}]")
        print(f"Matched: {matched_row['title']}")
        print(f"Reference Record ID: {matched_row['record_id']}\n")

# Test FAISS
faiss_search("waterproof device for swimming")

### 7. Code Sample 2: Local Vector Database using ChromaDB
# ChromaDB is a lightweight developer-focused vector database that runs entirely in-memory or locally on disk for free.

# !pip install -q chromadb

import chromadb
from chromadb.utils import embedding_functions

# 1. Initialize client and create a collection
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(name="products")

# 2. Add documents, metadata, and unique IDs
collection.add(
    documents=search_db['search_document'].tolist(),
    metadatas=[{"title": r['title'], "category": r['category']} for r in search_db['original_record_metadata']],
    ids=[str(rid) for rid in search_db['record_id']]
)

def chroma_search(query, n_results=1):
    results = collection.query(
        query_texts=[query],
        n_results=n_results
    )

    print(f"ChromaDB Search Query: \"{query}\"\n" + "="*40)
    for doc, metadata, doc_id in zip(results['documents'][0], results['metadatas'][0], results['ids'][0]):
        print(f"Matched Document: {doc}")
        print(f"Reference Record ID: {doc_id}")
        print(f"Metadata: {metadata}\n")

# Test ChromaDB
chroma_search("something for air allergies")