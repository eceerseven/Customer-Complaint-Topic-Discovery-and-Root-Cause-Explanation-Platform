# src/root_cause_rag_faiss.py
import os
import re
import sys
import subprocess
import numpy as np
import pandas as pd
from typing import Optional, Tuple, List

from openai import OpenAI

try:
    import faiss
except Exception:
    faiss = None

#  OPENAI API KEY AYARI (BURAYA YAZIN)
# =========================================================

os.environ["OPENAI_API_KEY"] = "API KEY BURAYA"

# =========================================================
# PATHS
# =========================================================
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
DATA_DIR = os.path.join(PROJECT_DIR, "data")

EMB_DIR = os.path.join(DATA_DIR, "embeddings")
TOPIC_DIR = os.path.join(DATA_DIR, "topics")
OUT_DIR = os.path.join(DATA_DIR, "root_cause")

os.makedirs(OUT_DIR, exist_ok=True)

EMB_NPY = os.path.join(EMB_DIR, "complaints_embeddings.npy")
META_FILE = os.path.join(EMB_DIR, "complaints_metadata.csv")

# expected topic outputs
ASSIGN_FILE = os.path.join(TOPIC_DIR, "cluster_assignments.csv")
SUMMARY_FILE = os.path.join(TOPIC_DIR, "cluster_summary.csv")

FAISS_INDEX_PATH = os.path.join(EMB_DIR, "complaints_faiss.index")

TOPIC_DISCOVERY_SCRIPT = os.path.join(PROJECT_DIR, "src", "topic_discovery.py")

# If topic outputs are missing, auto-run topic discovery:
AUTO_BUILD_TOPICS_IF_MISSING = True


# =========================================================
# OPENAI
# =========================================================
def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY bulunamadı.\n"
            "Windows PowerShell:\n"
            "  setx OPENAI_API_KEY \"YOUR_KEY\"\n"
            "Sonra terminali kapatıp aç ve tekrar dene."
        )
    return OpenAI(api_key=api_key)


# =========================================================
# UTILS
# =========================================================
def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if x.ndim == 1:
        denom = np.linalg.norm(x) + eps
        return x / denom
    denom = np.linalg.norm(x, axis=1, keepdims=True) + eps
    return x / denom


def safe_split_keywords(raw) -> list:
    if isinstance(raw, str) and raw.strip():
        parts = re.split(r"[;,]", raw)
        return [p.strip() for p in parts if p.strip()]
    return []


def detect_summary_columns(df_summary: pd.DataFrame) -> Tuple[str, str, Optional[str]]:
    cols = df_summary.columns.tolist()
    print("[DEBUG] cluster_summary columns:", cols)

    cand_cluster = [c for c in cols if any(k in c.lower() for k in ["cluster", "topic", "label", "id"])]
    cluster_col = cand_cluster[0] if cand_cluster else cols[0]

    cand_kw = [c for c in cols if any(k in c.lower() for k in ["keyword", "term", "phrase"]) and c != cluster_col]
    if cand_kw:
        kw_col = cand_kw[0]
    else:
        obj_cols = [c for c in cols if df_summary[c].dtype == "object" and c != cluster_col]
        kw_col = obj_cols[0] if obj_cols else (cols[1] if len(cols) > 1 else cols[0])

    cand_ex = [
        c for c in cols
        if any(k in c.lower() for k in ["example", "sample", "represent"])
        and c not in [cluster_col, kw_col]
    ]
    ex_col = cand_ex[0] if cand_ex else None

    print(f"[DETECT] cluster_col='{cluster_col}', keyword_col='{kw_col}', example_col='{ex_col}'")
    return cluster_col, kw_col, ex_col


def find_topic_files_fallback() -> Tuple[Optional[str], Optional[str]]:
    """
    If exact filenames don't exist, try to find similar ones in TOPIC_DIR.
    """
    if not os.path.exists(TOPIC_DIR):
        return None, None

    files = [f for f in os.listdir(TOPIC_DIR) if f.lower().endswith(".csv")]

    assign_candidates = [f for f in files if "assign" in f.lower() and "cluster" in f.lower()]
    summary_candidates = [f for f in files if "summary" in f.lower() and "cluster" in f.lower()]

    assign_path = os.path.join(TOPIC_DIR, assign_candidates[0]) if assign_candidates else None
    summary_path = os.path.join(TOPIC_DIR, summary_candidates[0]) if summary_candidates else None

    return assign_path, summary_path


def run_topic_discovery() -> None:
    """
    Run topic_discovery.py to generate cluster_assignments.csv and cluster_summary.csv.
    """
    if not os.path.exists(TOPIC_DISCOVERY_SCRIPT):
        raise FileNotFoundError(f"topic_discovery.py not found at: {TOPIC_DISCOVERY_SCRIPT}")

    print("[AUTO] Missing topic files. Running topic discovery to generate them...")
    print(f"[AUTO] Command: {sys.executable} {TOPIC_DISCOVERY_SCRIPT}")

    # Run from PROJECT_DIR so relative paths behave
    proc = subprocess.run(
        [sys.executable, TOPIC_DISCOVERY_SCRIPT],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True
    )

    print("----- topic_discovery.py STDOUT -----")
    print(proc.stdout.strip() if proc.stdout else "(empty)")
    print("----- topic_discovery.py STDERR -----")
    print(proc.stderr.strip() if proc.stderr else "(empty)")

    if proc.returncode != 0:
        raise RuntimeError("topic_discovery.py failed. See logs above.")


# =========================================================
# LOAD DATA (with auto-fix for missing topic files)
# =========================================================
def load_data():
    print("=== ROOT CAUSE (FAISS INTERNAL RAG) START ===")
    print("[LOAD] Loading metadata / assignments / summary / embeddings...")

    # embeddings + metadata must exist
    for p in [META_FILE, EMB_NPY]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing file: {p}")

    # topic outputs: try exact, fallback, else auto-run
    assign_path = ASSIGN_FILE
    summary_path = SUMMARY_FILE

    if not os.path.exists(assign_path) or not os.path.exists(summary_path):
        fb_assign, fb_summary = find_topic_files_fallback()

        if fb_assign and fb_summary:
            print("[WARN] Expected topic files missing, but found fallback CSVs:")
            print(f"       assignments: {fb_assign}")
            print(f"       summary    : {fb_summary}")
            assign_path, summary_path = fb_assign, fb_summary
        else:
            if AUTO_BUILD_TOPICS_IF_MISSING:
                run_topic_discovery()
            else:
                raise FileNotFoundError(
                    f"Missing topic files:\n- {assign_path}\n- {summary_path}\n"
                    f"Run: python src/topic_discovery.py"
                )

    # After auto-run, ensure exist
    if not os.path.exists(assign_path) or not os.path.exists(summary_path):
        raise FileNotFoundError(
            f"Topic files still missing after auto-build:\n- {assign_path}\n- {summary_path}"
        )

    # Load
    df_meta = pd.read_csv(META_FILE)       # doc_id + text_clean
    df_assign = pd.read_csv(assign_path)   # doc_id + cluster (+ maybe text_clean)
    df_summary = pd.read_csv(summary_path) # cluster summary

    print("[INFO] Metadata shape    :", df_meta.shape)
    print("[INFO] Assignments shape :", df_assign.shape)
    print("[INFO] Summary shape     :", df_summary.shape)

    if "text_clean" in df_assign.columns:
        print("[PATCH] df_assign contains 'text_clean' -> dropping to avoid duplication...")
        df_assign = df_assign.drop(columns=["text_clean"])

    # Merge
    if "doc_id" not in df_assign.columns:
        raise ValueError(f"Assignments missing 'doc_id'. Columns: {df_assign.columns.tolist()}")
    if "cluster" not in df_assign.columns:
        # allow alternative naming
        cluster_like = [c for c in df_assign.columns if "cluster" in c.lower() or "topic" in c.lower() or "label" in c.lower()]
        if not cluster_like:
            raise ValueError(f"Assignments missing cluster column. Columns: {df_assign.columns.tolist()}")
        df_assign = df_assign.rename(columns={cluster_like[0]: "cluster"})
        print(f"[PATCH] Renamed '{cluster_like[0]}' -> 'cluster' in assignments")

    if "doc_id" not in df_meta.columns or "text_clean" not in df_meta.columns:
        raise ValueError(f"Metadata must contain doc_id and text_clean. Columns: {df_meta.columns.tolist()}")

    df = df_assign.merge(df_meta[["doc_id", "text_clean"]], on="doc_id", how="left")

    before = len(df)
    df = df[~df["text_clean"].isna()]
    df = df[df["text_clean"].astype(str).str.strip() != ""]
    print(f"[INFO] Dropped empty text rows: {before - len(df)}")
    print("[INFO] Final df shape    :", df.shape)

    cluster_col, kw_col, ex_col = detect_summary_columns(df_summary)

    embeddings = np.load(EMB_NPY)
    print("[INFO] Embeddings shape  :", embeddings.shape)

    # Sanity
    if embeddings.shape[0] != len(df_meta):
        print("[WARN] embeddings rows != metadata rows")
        print(f"       embeddings: {embeddings.shape[0]} | metadata: {len(df_meta)}")
        print("       If doc_id is not aligned with embedding row index, retrieval may be wrong.")

    return df, df_summary, embeddings, cluster_col, kw_col, ex_col


# =========================================================
# FAISS INDEX
# =========================================================
def build_or_load_faiss_index(embeddings: np.ndarray):
    if faiss is None:
        raise ImportError(
            "FAISS import edilemedi. Kur:\n"
            "  pip install faiss-cpu\n"
            "Conda:\n"
            "  conda install -c pytorch faiss-cpu"
        )

    emb = embeddings.astype(np.float32)
    emb = l2_normalize(emb)
    d = emb.shape[1]

    if os.path.exists(FAISS_INDEX_PATH):
        print(f"[FAISS] Loading index: {FAISS_INDEX_PATH}")
        return faiss.read_index(FAISS_INDEX_PATH)

    print("[FAISS] Building index (IndexFlatIP + IDMap2)...")
    base = faiss.IndexFlatIP(d)
    index = faiss.IndexIDMap2(base)

    ids = np.arange(emb.shape[0]).astype(np.int64)
    index.add_with_ids(emb, ids)

    faiss.write_index(index, FAISS_INDEX_PATH)
    print(f"[FAISS] Saved index: {FAISS_INDEX_PATH}")
    return index


def retrieve_topk(index, query_vec: np.ndarray, k: int = 25) -> List[int]:
    q = query_vec.astype(np.float32).reshape(1, -1)
    q = l2_normalize(q)
    scores, ids = index.search(q, k)
    ids = ids.flatten().tolist()
    return [i for i in ids if i != -1]


# =========================================================
# PROMPT
# =========================================================
def build_prompt(
    cluster_id: int,
    total_n: int,
    cluster_n: int,
    cluster_keywords: list,
    evidence_texts: list,
    example_hint: Optional[str] = None,
):
    pct_total = (cluster_n / total_n) * 100.0 if total_n else 0.0

    trimmed = []
    for t in evidence_texts:
        t = str(t).strip()
        if t:
            trimmed.append(t[:450])
    trimmed = trimmed[:10]

    evidence_block = "\n".join([f"- {t}" for t in trimmed]) if trimmed else "- (no evidence retrieved)"
    kw_str = ", ".join(cluster_keywords[:25]) if cluster_keywords else "(none)"

    hint = ""
    if isinstance(example_hint, str) and example_hint.strip():
        hint = f"\nCluster representative example (hint): {example_hint.strip()[:300]}\n"

    return f"""
You are an expert root-cause analyst working in a domain-agnostic way (do not assume telecom, e-commerce, etc.).

CLUSTER CONTEXT:
- Cluster ID: {cluster_id}
- Cluster size: {cluster_n}
- Total dataset size: {total_n}
- Cluster share of all complaints: {pct_total:.2f}%

Top cluster keywords:
{kw_str}
{hint}
Retrieved evidence (real complaint texts from this dataset):
{evidence_block}

TASK:
Generate 3–5 root causes that explain WHY complaints in this cluster happen.

RULES:
- Do NOT mention person names, locations, or dates unless necessary to explain a causal factor.
- Do NOT reference evidence using labels like E1/E2.
- Focus on causal mechanisms (process failure, system issue, policy ambiguity, workflow delay, etc.), not descriptive metadata.
- For each root cause, provide:
  (a) A short cause title,
  (b) A clear explanation grounded in the evidence above,
  (c) An estimated share (%) within THIS CLUSTER (use approximate ranges like 20–30%).
- Shares across items should sum roughly to ~100%.

OUTPUT FORMAT (exact):
ROOT CAUSES:
1) <Title> — <Explanation> — <Estimated share>
2) ...
""".strip()


# =========================================================
# OPENAI GENERATION
# =========================================================
def generate_root_cause(client: OpenAI, prompt: str, model: str = "gpt-4o-mini") -> Optional[str]:
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You produce concise, evidence-grounded root cause analyses."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=500,
        )
        return resp.choices[0].message.content
    except Exception as e:
        print("[ERROR] OpenAI API error:", e)
        return None


# =========================================================
# MAIN
# =========================================================
def main():
    df, df_summary, embeddings, cluster_col, kw_col, ex_col = load_data()
    client = get_openai_client()
    index = build_or_load_faiss_index(embeddings)

    total_n = len(df)
    clusters = sorted([int(c) for c in df["cluster"].unique() if int(c) != -1])

    print("[INFO] Clusters to process:", clusters)
    results = []

    # Map doc_id -> text
    id_to_text = dict(zip(df["doc_id"].astype(int), df["text_clean"].astype(str)))

    for cid in clusters:
        subset = df[df["cluster"] == cid].copy()
        cluster_n = len(subset)
        print(f"\n=== CLUSTER {cid} | n={cluster_n} | share={(cluster_n/total_n*100):.2f}% ===")

        # Summary row
        row = df_summary[df_summary[cluster_col] == cid]
        keywords = []
        example_hint = None
        if not row.empty:
            keywords = safe_split_keywords(row[kw_col].iloc[0])
            if ex_col and ex_col in row.columns:
                example_hint = row[ex_col].iloc[0]

        # Centroid query
        doc_ids = subset["doc_id"].astype(int).tolist()
        valid_doc_ids = [i for i in doc_ids if 0 <= i < embeddings.shape[0]]
        if not valid_doc_ids:
            print("[WARN] No valid doc_ids for this cluster. Skipping.")
            continue

        cluster_emb = embeddings[np.array(valid_doc_ids)]
        centroid = l2_normalize(cluster_emb.mean(axis=0))

        top_ids = retrieve_topk(index, centroid, k=30)

        # Prefer evidence from same cluster, then fill from others
        subset_set = set(valid_doc_ids)
        same_cluster = []
        other_cluster = []

        for did in top_ids:
            txt = id_to_text.get(int(did), "")
            if not txt:
                continue
            if int(did) in subset_set:
                same_cluster.append(txt)
            else:
                other_cluster.append(txt)

        evidence_texts = (same_cluster[:8] + other_cluster[:4])[:10]
        if len(evidence_texts) < 6:
            extra = subset["text_clean"].sample(min(10, cluster_n), random_state=42).tolist()
            evidence_texts = (evidence_texts + extra)[:10]

        prompt = build_prompt(
            cluster_id=cid,
            total_n=total_n,
            cluster_n=cluster_n,
            cluster_keywords=keywords,
            evidence_texts=evidence_texts,
            example_hint=example_hint,
        )

        print("[API] Calling OpenAI...")
        root_cause = generate_root_cause(client, prompt, model="gpt-4o-mini")
        if root_cause is None:
            print("[WARN] Root cause generation failed for this cluster.")
            continue

        results.append({
            "cluster": cid,
            "num_items": cluster_n,
            "cluster_share_pct": round((cluster_n / total_n) * 100.0, 4),
            "keywords": ", ".join(keywords),
            "root_cause": root_cause
        })

    out_path = os.path.join(OUT_DIR, "root_cause_output.csv")
    pd.DataFrame(results).to_csv(out_path, index=False)
    print("\n=== ROOT CAUSE DONE  ===")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
