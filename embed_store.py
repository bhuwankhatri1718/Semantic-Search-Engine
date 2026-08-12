import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Load a pretrained transformer model that converts sentences into vectors.
# 'all-MiniLM-L6-v2' is small, fast, and good quality — ideal for learning/prototyping.
MODEL_NAME = "all-MiniLM-L6-v2"

def load_documents(path="data/documents.json"):
    with open(path, "r") as f:
        return json.load(f)

def build_index():
    docs = load_documents()
    texts = [doc["text"] for doc in docs]

    print("Loading transformer model...")
    model = SentenceTransformer(MODEL_NAME)

    print("Encoding documents into embeddings...")
    # This runs each sentence through the transformer and outputs
    # a fixed-size vector (384 dimensions for this model) that captures its meaning.
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

    # Normalize vectors so we can use cosine similarity via inner product (IndexFlatIP)
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # IP = inner product = cosine similarity (after normalization)
    index.add(embeddings)

    # Save index and metadata to disk so we don't recompute every time
    faiss.write_index(index, "faiss_index.bin")
    with open("doc_metadata.json", "w") as f:
        json.dump(docs, f)

    print(f"Indexed {len(docs)} documents. Saved to faiss_index.bin")

if __name__ == "__main__":
    build_index()