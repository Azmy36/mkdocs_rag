import glob
import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer
import faiss
import os

DOCS_PATH = "data/mkdocs_docs/**/*.md"
IMAGE_PATHS = ["images/*.png", "images/*.jpg", "images/*.jpeg"]

text_model = SentenceTransformer("clip-ViT-B-32")
image_model = SentenceTransformer("clip-ViT-B-32")

def load_text_chunks():
    md_files = glob.glob(DOCS_PATH, recursive=True)
    chunks = []

    chunk_size = 500
    overlap = 80

    for fpath in md_files:
        try:
            doc = open(fpath, "r", encoding="utf-8").read()
        except:
            continue

        # REMOVE ALL DIFF/GIT PATCH FILES
        if (
            doc.startswith("diff --git")
            or "++ b/" in doc
            or "-- a/" in doc
            or "@@ " in doc[:200]
        ):
            print("[SKIP DIFF]", fpath)
            continue

        doc = doc.strip()
        start = 0

        while start < len(doc):
            end = start + chunk_size
            chunk = doc[start:end]

            chunks.append({
                "page_content": chunk,
                "metadata": {
                    "type": "text",
                    "source": fpath
                }
            })

            start = end - overlap

    print("[INFO] Loaded", len(chunks), "clean text chunks.")
    return chunks


def load_images():
    files = []
    for pattern in IMAGE_PATHS:
        files.extend(glob.glob(pattern))

    docs = []
    for path in files:
        try:
            img = Image.open(path).convert("RGB")
            docs.append({
                "image": img,
                "metadata": {
                    "type": "image",
                    "source": path
                }
            })
        except:
            pass

    print("[INFO] Loaded", len(docs), "images.")
    return docs


def build_index():
    text_docs = load_text_chunks()
    text_vecs = text_model.encode(
        [d["page_content"] for d in text_docs],
        convert_to_numpy=True
    ).astype("float32")

    image_docs = load_images()
    image_vecs = []

    for d in image_docs:
        v = image_model.encode([d["image"]], convert_to_numpy=True)[0]
        image_vecs.append(v)

    if len(image_vecs) > 0:
        image_vecs = np.vstack(image_vecs).astype("float32")
    else:
        image_vecs = np.zeros((0, text_vecs.shape[1]), dtype="float32")

    all_vecs = np.vstack([text_vecs, image_vecs]).astype("float32")

    dim = all_vecs.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(all_vecs)

    faiss.write_index(index, "faiss_index.bin")
    np.save("faiss_metadata.npy", text_docs + image_docs, allow_pickle=True)

    print("[DONE] Index built.")
    print("Text chunks:", len(text_docs))
    print("Images:", len(image_docs))
    print("Dim:", dim)


if __name__ == "__main__":
    build_index()
