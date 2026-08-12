import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

class SemanticSearchEngine:
    def __init__(self, index_path="faiss_index.bin", metadata_path="doc_metadata.json"):
        print("Loading model and index...")
        self.model = SentenceTransformer(MODEL_NAME)
        self.index = faiss.read_index(index_path)
        with open(metadata_path, "r") as f:
            self.docs = json.load(f)

    def search(self, query, top_k=3):
        # Convert the query into the same vector space as the documents
        query_vector = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vector)

        # Search FAISS for the top_k closest document vectors
        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            doc = self.docs[idx]
            results.append({
                "id": doc["id"],
                "text": doc["text"],
                "score": float(score)
            })
        return results

if __name__ == "__main__":
    engine = SemanticSearchEngine()
    while True:
        query = input("\nEnter your search query (or 'exit'): ")
        if query.lower() == "exit":
            break
        results = engine.search(query, top_k=3)
        print("\nTop results:")
        for r in results:
            print(f"  [{r['score']:.3f}] {r['text']}")