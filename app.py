from flask import Flask, request, jsonify
from search_engine import SemanticSearchEngine

app = Flask(__name__)
engine = SemanticSearchEngine()

@app.route("/")
def home():
    return {
        "message": "Semantic Search Engine API is running.",
        "usage": "/search?q=your+query&k=3"
    }

@app.route("/search", methods=["GET"])
def search():
    query = request.args.get("q", "")
    top_k = int(request.args.get("k", 3))
    if not query:
        return jsonify({"error": "Missing query parameter 'q'"}), 400
    results = engine.search(query, top_k=top_k)
    return jsonify({"query": query, "results": results})

if __name__ == "__main__":
    app.run(debug=True, port=5000)