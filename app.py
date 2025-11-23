import numpy as np
import faiss
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from groq import Groq
import os

# Load FAISS index + metadata
index = faiss.read_index("faiss_index.bin")
metadata = np.load("faiss_metadata.npy", allow_pickle=True)

# Load models
text_model = SentenceTransformer("clip-ViT-B-32")
image_model = SentenceTransformer("clip-ViT-B-32")

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

app = FastAPI()

class Query(BaseModel):
    question: str

# -------------------------
#   FIXED FUNCTION
# -------------------------
def embed_query(query):
    return text_model.encode(query, convert_to_numpy=True).astype("float32")


# -------------------------
#   ASK ENDPOINT
# -------------------------
@app.post("/ask")
def ask(q: Query):
    q_vec = embed_query(q.question).reshape(1, -1)

    distances, indices = index.search(q_vec, 5)
    retrieved = [metadata[i] for i in indices[0]]

    text_context = ""
    image_sources = []

    for doc in retrieved:
        doc_type = doc["metadata"]["type"]
        
        if doc_type == "text":
            text_context += doc["page_content"] + "\n\n"

        elif doc_type == "image":
            image_sources.append(doc["metadata"]["source"])

    prompt = f"""
You are an MkDocs expert. Answer using ONLY the context below.

Context:
{text_context}

Question: {q.question}
"""

    chat = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )

    answer = chat.choices[0].message.content

    return {
        "answer": answer,
        "retrieved_images": image_sources,
        "used_context": text_context
    }
