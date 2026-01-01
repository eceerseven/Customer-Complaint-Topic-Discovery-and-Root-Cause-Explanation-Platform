# src/build_faiss_index.py

import os
import numpy as np

try:
    import faiss
except Exception:
    faiss = None


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB_DIR = os.path.join(BASE_DIR, "data", "embeddings")

EMB_NPY = os.path.join(EMB_DIR, "complaints_embeddings.npy")
FAISS_INDEX_PATH = os.path.join(EMB_DIR, "complaints_faiss.index")


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True) + eps
    return x / denom


def main():
    print("=== BUILD FAISS INDEX START ===")

    if faiss is None:
        raise ImportError(
            "FAISS import edilemedi. Kurulum:\n"
            "  pip install faiss-cpu"
        )

    if not os.path.exists(EMB_NPY):
        raise FileNotFoundError(f"Embeddings file not found: {EMB_NPY}")

    emb = np.load(EMB_NPY).astype(np.float32)

    # Ensure normalized for cosine via inner product
    emb = l2_normalize(emb)

    d = emb.shape[1]
    print(f"[INFO] Embeddings shape: {emb.shape} | dim={d}")

    if os.path.exists(FAISS_INDEX_PATH):
        print(f"[INFO] Index already exists: {FAISS_INDEX_PATH}")
        print("      (Delete it if you want to rebuild.)")
        return

    base = faiss.IndexFlatIP(d)
    index = faiss.IndexIDMap2(base)

    ids = np.arange(emb.shape[0]).astype(np.int64)  # doc_id assumed == row index
    index.add_with_ids(emb, ids)

    faiss.write_index(index, FAISS_INDEX_PATH)
    print(f"[SAVE] FAISS index written: {FAISS_INDEX_PATH}")
    print("=== BUILD FAISS INDEX DONE  ===")


if __name__ == "__main__":
    main()
