# src/topic_discovery.py

import os
import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import text as sk_text
import umap
import hdbscan


# =============================
#  PATHS & CONFIG
# =============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EMB_DIR = os.path.join(BASE_DIR, "data", "embeddings")
TOPIC_DIR = os.path.join(BASE_DIR, "data", "topics")

EMB_FILE = os.path.join(EMB_DIR, "complaints_embeddings.npy")
META_FILE = os.path.join(EMB_DIR, "complaints_metadata.csv")

os.makedirs(TOPIC_DIR, exist_ok=True)

# --- UMAP params ---
UMAP_N_COMPONENTS = 15
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.10
UMAP_METRIC = "cosine"
UMAP_RANDOM_STATE = 42

# --- HDBSCAN params ---
HDBSCAN_MIN_CLUSTER_SIZE = 25
HDBSCAN_MIN_SAMPLES = 5
HDBSCAN_METRIC = "euclidean"
HDBSCAN_SELECTION_METHOD = "leaf"

# --- TF-IDF params (coherence odaklı) ---
TFIDF_TOP_K = 7
TFIDF_MAX_DF = 0.55
TFIDF_MIN_DF = 3
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z]+\b"

# --- NOISE second pass ---
TARGET_NOISE_PCT = 0.08        # %8 hedef
NOISE_ASSIGN_MIN_SIM = 0.45

# --- Label iyileştirme ---
LABEL_COMMON_CLUSTER_PCT = 0.35
LABEL_TOP_N = 3


# =============================
#  KEYWORD CLEANING
# =============================
MONTHS = r"(jan|january|feb|february|mar|march|apr|april|may|jun|june|jul|july|aug|august|sep|sept|september|oct|october|nov|november|dec|december)"
DATE_RE = re.compile(
    rf"\b({MONTHS})\b|\b\d{{1,2}}[/-]\d{{1,2}}([/-]\d{{2,4}})?\b|\b\d{{4}}\b",
    re.IGNORECASE
)

US_STATE_ABBR = {
    "al","ak","az","ar","ca","co","ct","de","fl","ga","hi","id","il","in","ia","ks","ky","la","me","md","ma","mi","mn","ms","mo","mt",
    "ne","nv","nh","nj","nm","ny","nc","nd","oh","ok","or","pa","ri","sc","sd","tn","tx","ut","vt","va","wa","wv","wi","wy","dc"
}

GENERIC_NOISE = {
    "comcast", "xfinity", "company", "customer", "customers", "service", "services",
    "phone", "call", "called", "told", "said", "time", "month", "day", "years", "year",
    "just", "like", "dont", "did", "get", "got", "one", "also"
}


def clean_keyword_term_basic(term: str) -> str:
    t = term.strip().lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    if not t:
        return ""
    if DATE_RE.search(t):
        return ""
    if " " not in t and t in US_STATE_ABBR:
        return ""
    if len(t) <= 2:
        return ""
    if all(p in GENERIC_NOISE for p in t.split()):
        return ""
    return t


# =============================
#  STOPWORDS
# =============================
def build_extended_stopwords() -> list:
    sw = set(sk_text.ENGLISH_STOP_WORDS)

    domain_sw = {
        "customer", "customers", "service", "services", "company", "support",
        "call", "called", "phone", "agent", "representative", "rep",
        "told", "said", "would", "could", "can", "cant", "dont", "didnt",
        "get", "got", "getting", "make", "made", "time", "times",
        "month", "months", "day", "days", "year", "years", "week", "weeks",
        "please", "help", "thanks", "thank", "hello", "hi",
        "issue", "issues", "problem", "problems", "account", "bill", "billing",
        "comcast", "xfinity"
    }

    sw |= domain_sw
    return list(sw)   # sklearn uyumlu


# =============================
#  LOAD
# =============================
def load_embeddings_and_metadata():
    print("=== TOPIC DISCOVERY START ===")

    embeddings = np.load(EMB_FILE)
    meta_df = pd.read_csv(META_FILE)

    meta_df["doc_id"] = meta_df["doc_id"].astype(int)

    if len(meta_df) != embeddings.shape[0]:
        raise ValueError("Embedding / metadata row mismatch")

    return embeddings, meta_df


# =============================
#  UMAP
# =============================
def reduce_dimensionality(embeddings: np.ndarray) -> np.ndarray:
    reducer = umap.UMAP(
        n_components=UMAP_N_COMPONENTS,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=UMAP_RANDOM_STATE,
    )
    return reducer.fit_transform(embeddings)


# =============================
#  HDBSCAN
# =============================
def cluster_with_hdbscan(emb_reduced: np.ndarray) -> np.ndarray:
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
        min_samples=HDBSCAN_MIN_SAMPLES,
        metric=HDBSCAN_METRIC,
        cluster_selection_method=HDBSCAN_SELECTION_METHOD,
    )
    labels = clusterer.fit_predict(emb_reduced)

    print(f"[INFO] clusters={len(set(labels)) - (1 if -1 in labels else 0)}")
    print(f"[INFO] noise={int((labels == -1).sum())}")

    return labels


# =============================
#  NOISE REASSIGN
# =============================
def _l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def reassign_noise_to_existing_clusters(embeddings, labels):
    labels = labels.copy()
    noise_idx = np.where(labels == -1)[0]

    if len(noise_idx) == 0:
        return labels

    cluster_ids = [c for c in np.unique(labels) if c != -1]
    centroids = np.vstack([embeddings[labels == c].mean(axis=0) for c in cluster_ids])
    centroids = _l2(centroids)

    sims = _l2(embeddings[noise_idx]) @ centroids.T
    best = np.argmax(sims, axis=1)
    best_sim = sims[np.arange(len(best)), best]

    mask = best_sim >= NOISE_ASSIGN_MIN_SIM
    labels[noise_idx[mask]] = np.array(cluster_ids)[best[mask]]

    return labels


def assign_remaining_noise_to_other(labels):
    noise_idx = np.where(labels == -1)[0]
    if len(noise_idx) == 0:
        return labels, None

    other_id = int(max(labels)) + 1
    labels[noise_idx] = other_id

    with open(os.path.join(TOPIC_DIR, "other_topic_id.txt"), "w") as f:
        f.write(str(other_id))

    return labels, other_id


# =============================
#  TF-IDF
# =============================
def extract_keywords_per_cluster(meta_df, labels, other_id):
    df = meta_df.copy()
    df["cluster"] = labels

    # ✅ (1) X satırlarıyla index uyumu için dfc reset_index
    dfc = df[df["cluster"] != -1].copy().reset_index(drop=True)

    vectorizer = TfidfVectorizer(
        max_df=TFIDF_MAX_DF,
        min_df=TFIDF_MIN_DF,
        ngram_range=TFIDF_NGRAM_RANGE,
        stop_words=build_extended_stopwords(),
        token_pattern=TFIDF_TOKEN_PATTERN,
        sublinear_tf=True
    )

    X = vectorizer.fit_transform(dfc["text_clean"].astype(str))
    terms = np.array(vectorizer.get_feature_names_out())

    def _expand_to_unigrams_for_coherence(kws):
        """
        ✅ (2) Coherence hesabı app.py'de token-set ile yapıldığı için:
        phrase/ngram keyword'leri unigrama genişletiyoruz.
        Böylece keyword'ler metindeki tokenlarla eşleşiyor → coherence düşmez/None olmaz.
        """
        out = []
        seen = set()
        for kw in kws:
            if not kw:
                continue
            parts = kw.split()
            for p in parts:
                p2 = clean_keyword_term_basic(p)
                if p2 and p2 not in seen:
                    seen.add(p2)
                    out.append(p2)
        return out

    rows = []
    clusters = sorted(dfc["cluster"].unique())

    for cid in clusters:
        # ✅ X satırlarıyla uyumlu pozisyon indexi kullan
        pos = np.where(dfc["cluster"].to_numpy() == cid)[0]
        if len(pos) == 0:
            continue

        mean = np.asarray(X[pos].mean(axis=0)).ravel()
        top = mean.argsort()[::-1][:TFIDF_TOP_K]

        # TF-IDF'ten gelen term'leri temizle
        kws_raw = [clean_keyword_term_basic(terms[i]) for i in top]
        kws_raw = [k for k in kws_raw if k]

        # ✅ coherence-friendly keyword listesi (unigram)
        kws = _expand_to_unigrams_for_coherence(kws_raw)[:TFIDF_TOP_K]
        # fallback: çok agresif temizlendiyse raw’dan kalanları ekle
        if len(kws) < 2:
            kws = (kws + kws_raw)[:TFIDF_TOP_K]
            kws = [k for k in kws if k]

        rows.append({
            "id": int(cid),
            "size": int(len(pos)),
            "keywords": ", ".join(kws),
            "short_keywords": ", ".join(kws[:LABEL_TOP_N]),
            "is_other": bool(other_id is not None and cid == other_id)
        })

    summary = pd.DataFrame(rows).sort_values("size", ascending=False)
    summary.to_csv(os.path.join(TOPIC_DIR, "cluster_summary.csv"), index=False)

    # assignments aynı kalır
    df["cluster_raw"] = labels
    df.to_csv(os.path.join(TOPIC_DIR, "cluster_assignments.csv"), index=False)

    return


# =============================
#  MAIN
# =============================
def main():
    embeddings, meta_df = load_embeddings_and_metadata()
    emb_red = reduce_dimensionality(embeddings)
    labels = cluster_with_hdbscan(emb_red)
    labels = reassign_noise_to_existing_clusters(embeddings, labels)
    labels, other_id = assign_remaining_noise_to_other(labels)
    extract_keywords_per_cluster(meta_df, labels, other_id)
    print("=== TOPIC DISCOVERY DONE ===")


if __name__ == "__main__":
    main()
