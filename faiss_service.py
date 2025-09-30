from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os

app = Flask(__name__)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Carpeta con los .txt
data_folder = "data"

documents = []

# Leer todos los documentos
for filename in os.listdir(data_folder):
    if filename.endswith(".txt"):
        filepath = os.path.join(data_folder, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
            documents.append({
                "id": len(documents),
                "filename": filename,
                "text": text
            })

texts = [doc["text"] for doc in documents]
embeddings = model.encode(texts, convert_to_numpy=True)

# Crear índice FAISS
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print(f"FAISS index creado con {len(documents)} documentos.")

@app.route("/search", methods=["POST"])
def search():
    data = request.get_json()
    query = data.get("query", "")
    k = data.get("k", 1)

    query_embedding = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding, k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        results.append({
            "id": documents[idx]["id"],
            "filename": documents[idx]["filename"],
            "text": documents[idx]["text"],
            "distance": float(dist)
        })

    return jsonify({"results": results})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
