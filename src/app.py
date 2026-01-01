# src/app.py

import streamlit as st
import pandas as pd
import os
import plotly.express as px
import re
import subprocess
import sys
import shutil
from pathlib import Path
import numpy as np
import json

# sklearn (sadece istediğimiz metrikler)
try:
    from sklearn.metrics import silhouette_score
except Exception:
    silhouette_score = None

# Optional: FAISS (precision metriği için)
try:
    import faiss  # type: ignore
except Exception:
    faiss = None

# ==============================================================================
# AYARLAR
# ==============================================================================
OPENAI_API_KEY_FIXED = "API KEY BURAYA"

st.set_page_config(
    page_title="Müşteri Şikayet Analiz Platformu",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
<style>
    .metric-card { background-color: #f0f2f6; border-radius: 10px; padding: 15px; margin: 10px 0; }
    .root-cause-card { background-color: #ffffff; border: 1px solid #e0e0e0; border-radius: 8px; padding: 15px; margin-bottom: 10px; border-left: 5px solid #ff4b4b; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; font-weight: bold; }
    .small-note { color: #6b7280; font-size: 0.9rem; }
</style>
""",
    unsafe_allow_html=True
)

# ==============================================================================
# PATH
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
ROOT_CAUSE_DIR = DATA_DIR / "root_cause"
TOPICS_DIR = DATA_DIR / "topics"
EMB_DIR = DATA_DIR / "embeddings"
EVAL_DIR = DATA_DIR / "eval"

ROOT_CAUSE_FILE = ROOT_CAUSE_DIR / "root_cause_output.csv"
EVAL_FILE = ROOT_CAUSE_DIR / "root_cause_output_evaluated.csv"
OTHER_ID_FILE = TOPICS_DIR / "other_topic_id.txt"

# Evaluation input dosyaları (pipeline çıktıları)
EMB_NPY = EMB_DIR / "complaints_embeddings.npy"
META_CSV = EMB_DIR / "complaints_metadata.csv"
ASSIGN_CSV = TOPICS_DIR / "cluster_assignments.csv"
SUMMARY_CSV = TOPICS_DIR / "cluster_summary.csv"
FAISS_INDEX = EMB_DIR / "complaints_faiss.index"

# metrikleri diske yazmak için
METRICS_JSON = EVAL_DIR / "metrics.json"

# ==============================================================================
# SESSION STATE
# ==============================================================================
if "run_id" not in st.session_state:
    st.session_state.run_id = 0

if "last_error" not in st.session_state:
    st.session_state.last_error = ""

if "analysis_ready" not in st.session_state:
    st.session_state.analysis_ready = False

if "selected_cluster" not in st.session_state:
    st.session_state.selected_cluster = None

if "eval_metrics" not in st.session_state:
    st.session_state.eval_metrics = None

if "eval_error" not in st.session_state:
    st.session_state.eval_error = ""

# ==============================================================================
# HELPERS
# ==============================================================================
def _file_nonempty(p: Path) -> bool:
    try:
        return p.exists() and p.is_file() and p.stat().st_size > 0
    except Exception:
        return False


def _safe_read_csv(p: Path):
    if not _file_nonempty(p):
        return None
    try:
        return pd.read_csv(p)
    except pd.errors.EmptyDataError:
        return None
    except Exception:
        return None


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """BOM + boşluk temizliği (kolon adı kaynaklı KeyError'ları azaltır)."""
    if df is None:
        return df
    df = df.copy()
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df


def read_other_id():
    try:
        if OTHER_ID_FILE.exists():
            txt = OTHER_ID_FILE.read_text(encoding="utf-8").strip()
            return int(txt) if txt else None
    except Exception:
        pass
    return None


def clean_previous_analysis():
    folders_to_clean = [
        DATA_DIR / "processed",
        DATA_DIR / "embeddings",
        DATA_DIR / "topics",
        DATA_DIR / "root_cause",
        DATA_DIR / "eval",
    ]
    for folder in folders_to_clean:
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)

    st.session_state.analysis_ready = False
    st.session_state.last_error = ""
    st.session_state.selected_cluster = None
    st.session_state.eval_metrics = None
    st.session_state.eval_error = ""
    st.cache_data.clear()


def save_uploaded_file(uploaded_file):
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    # eski raw dosyaları temizle
    for f in DATA_RAW_DIR.glob("*"):
        try:
            f.unlink()
        except Exception:
            pass

    file_path = DATA_RAW_DIR / "complaints.csv"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path


def outputs_exist():
    return _file_nonempty(EVAL_FILE) or _file_nonempty(ROOT_CAUSE_FILE)

# ==============================================================================
# EVALUATION HELPERS
# ==============================================================================
def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    if x.ndim == 1:
        return x / (np.linalg.norm(x) + eps)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def _safe_split_keywords(s):
    if not isinstance(s, str):
        return []
    return [p.strip().lower() for p in s.split(",") if p.strip()]


def npmi_for_topic(texts, words):
    """
    SAFE NPMI coherence:
    - topic textleri boşsa veya token çıkmıyorsa None döner
    - division by zero / pij==1 gibi edge-case'ler crash ettirmez
    """
    import math
    if not words or len(words) < 2:
        return None

    docs = []
    for t in texts:
        toks = re.findall(r"[a-zA-Z']+", str(t).lower())
        if toks:
            docs.append(set(toks))

    N = len(docs)
    if N == 0:
        return None

    def p1(w):
        return sum(1 for d in docs if w in d) / N

    def p2(a, b):
        return sum(1 for d in docs if (a in d and b in d)) / N

    scores = []
    for i in range(len(words)):
        for j in range(i + 1, len(words)):
            wi, wj = words[i], words[j]
            pwi, pwj = p1(wi), p1(wj)
            pij = p2(wi, wj)

            if pij <= 0 or pwi <= 0 or pwj <= 0:
                continue
            if pij >= 1.0:
                continue

            denom = -math.log(pij)
            if denom <= 0:
                continue

            pmi = math.log(pij / (pwi * pwj))
            npmi = pmi / denom

            if not (np.isnan(npmi) or np.isinf(npmi)):
                scores.append(npmi)

    return float(np.mean(scores)) if scores else None


def _interpret_metric(name: str, value):
    if value is None:
        return ("-", "Hesaplanamadı / veri yetersiz", "")

    # 1) Silhouette (cosine)
    if name == "silhouette_cosine":
        meaning = (
            "Embedding uzayında kümelerin ne kadar iyi ayrıştığını ölçer: "
            "aynı küme içi benzerlik yüksek, farklı kümeler arası benzerlik düşük olmalı. "
            "Aralık: −1..1, yüksek daha iyi."
        )
        if value >= 0.25:
            label = "İyi"
        elif value >= 0.10:
            label = "Orta"
        else:
            label = "Zayıf"
        thr = "Pratik yorum: >0.25 iyi, 0.10–0.25 orta, <0.10 zayıf"
        return (label, meaning, thr)

    # 2) Coherence (NPMI)
    if name == "topic_coherence_npmi_avg":
        meaning = (
            "Topic keyword’lerinin metinlerde birlikte görülme tutarlılığını ölçer. "
            "Keyword’ler aynı şikayetlerde birlikte geçiyorsa coherence yükselir. "
            "Genelde 0’a yakın/negatif değerler dağınık topic’lere işaret eder; daha yüksek daha iyi."
        )
        if value >= 0.20:
            label = "İyi"
        elif value >= 0.10:
            label = "Orta"
        elif value >= 0.0:
            label = "Zayıf"
        else:
            label = "Negatif"
        thr = "Pratik yorum: >0.20 iyi, 0.10–0.20 orta, 0–0.10 zayıf, <0 negatif"
        return (label, meaning, thr)

    # 3) Topic diversity
    if name == "topic_diversity":
        meaning = (
            "Topic’lerdeki keyword’lerin birbirinden ne kadar farklı olduğunu ölçer (unique/total). "
            "Çok tekrarlı keyword’ler varsa diversity düşer; daha ayırt edici topic’ler için yüksek olması istenir."
        )
        if value >= 0.70:
            label = "İyi"
        elif value >= 0.50:
            label = "Orta"
        else:
            label = "Düşük"
        thr = "Pratik yorum: >0.70 iyi, 0.50–0.70 orta, <0.50 düşük"
        return (label, meaning, thr)

    # 4) FAISS Precision@30
    if name == "faiss_precision_at_30_avg":
        meaning = (
            "FAISS ile bir topic’in centroid’ine en yakın bulunan ilk 30 kaydın "
            "ne kadarının aynı topic’ten geldiğini ölçer. "
            "Yani retrieval sonuçları 'topic saf' mı? Yüksek = daha tutarlı retrieval."
        )
        if value >= 0.70:
            label = "İyi"
        elif value >= 0.50:
            label = "Orta"
        else:
            label = "Zayıf"
        thr = "Pratik yorum: >0.70 iyi, 0.50–0.70 orta, <0.50 zayıf"
        return (label, meaning, thr)

    return ("-", "Tanımsız metrik", "")

# ==============================================================================
# EVALUATION (SADECE 4 METRİK)
# ==============================================================================
def compute_eval_metrics():
    if silhouette_score is None:
        return None, "scikit-learn kurulu değil. `pip install scikit-learn`"

    needed = [EMB_NPY, META_CSV, ASSIGN_CSV, SUMMARY_CSV]
    missing = [str(p) for p in needed if not _file_nonempty(p)]
    if missing:
        return None, "Metrik için eksik çıktı dosyaları: " + ", ".join(missing)

    emb = np.load(str(EMB_NPY)).astype(np.float32)

    meta = _clean_columns(pd.read_csv(str(META_CSV)))
    assign = _clean_columns(pd.read_csv(str(ASSIGN_CSV)))
    summary = _clean_columns(pd.read_csv(str(SUMMARY_CSV)))

    # meta zorunlu kolonlar
    if "doc_id" not in meta.columns:
        return None, f"complaints_metadata.csv içinde doc_id yok. Kolonlar: {meta.columns.tolist()}"

    # ✅ coherence için text_clean gerekli
    if "text_clean" not in meta.columns:
        alt_text_cols = ["text_for_model", "text", "complaint_text", "complaint", "message", "content"]
        found = None
        for c in alt_text_cols:
            if c in meta.columns:
                found = c
                break
        if found is None:
            return None, f"Metadata'da text kolonu yok (text_clean / alternatifleri). Kolonlar: {meta.columns.tolist()}"
        meta = meta.rename(columns={found: "text_clean"})

    # assign zorunlu kolonlar
    if "doc_id" not in assign.columns or "cluster" not in assign.columns:
        return None, f"cluster_assignments.csv içinde doc_id/cluster yok. Kolonlar: {assign.columns.tolist()}"

    # numerik normalize
    meta = meta.copy()
    assign = assign.copy()

    meta["doc_id"] = pd.to_numeric(meta["doc_id"], errors="coerce")
    assign["doc_id"] = pd.to_numeric(assign["doc_id"], errors="coerce")
    assign["cluster"] = pd.to_numeric(assign["cluster"], errors="coerce")

    meta = meta.dropna(subset=["doc_id"]).copy()
    assign = assign.dropna(subset=["doc_id", "cluster"]).copy()

    meta["doc_id"] = meta["doc_id"].astype(int)
    assign["doc_id"] = assign["doc_id"].astype(int)
    assign["cluster"] = assign["cluster"].astype(int)

    # ✅ KRİTİK FIX:
    # assign dosyasında text_clean da olabiliyor -> merge sonrası text_clean_x/y olur ve KeyError çıkar.
    # Bu yüzden assign'den sadece doc_id + cluster alıyoruz.
    assign_small = assign[["doc_id", "cluster"]].copy()

    dfm = meta.merge(assign_small, on="doc_id", how="inner")
    dfm = _clean_columns(dfm)

    # embeddings alignment: doc_id ile indexleme
    doc_ids = dfm["doc_id"].to_numpy()
    in_range = (doc_ids >= 0) & (doc_ids < emb.shape[0])
    if not in_range.all():
        dfm = dfm.loc[in_range].reset_index(drop=True)
        doc_ids = dfm["doc_id"].to_numpy()

    X = emb[doc_ids]
    labels_final = dfm["cluster"].astype(int).to_numpy()

    metrics = {}

    # 1) silhouette (cosine) - en az 2 topic olmalı
    if len(np.unique(labels_final)) >= 2 and len(labels_final) >= 10:
        try:
            metrics["silhouette_cosine"] = float(
                silhouette_score(_l2_normalize(X), labels_final, metric="cosine")
            )
        except Exception:
            metrics["silhouette_cosine"] = None
    else:
        metrics["silhouette_cosine"] = None

    # 2) topic diversity (summary keywords)
    all_kw = []
    for _, r in summary.iterrows():
        kws = _safe_split_keywords(r.get("keywords", ""))[:10]
        all_kw.extend(kws)
    uniq = len(set(all_kw))
    total = len(all_kw) if len(all_kw) > 0 else 1
    metrics["topic_diversity"] = float(uniq / total)

    # 3) coherence (NPMI): topic bazlı hesaplayıp ortalama
    coherence_scores = []
    for _, r in summary.iterrows():
        cid = r.get("id", r.get("cluster_id", r.get("cluster", None)))
        if cid is None:
            continue
        try:
            cid_int = int(cid)
        except Exception:
            continue

        kws = _safe_split_keywords(r.get("keywords", ""))[:10]
        texts = dfm.loc[dfm["cluster"].astype(int) == cid_int, "text_clean"].astype(str).tolist()
        if not texts:
            continue

        c = npmi_for_topic(texts, kws)
        if c is not None:
            coherence_scores.append(c)

    metrics["topic_coherence_npmi_avg"] = float(np.mean(coherence_scores)) if coherence_scores else None

    # 4) FAISS Precision@30 (index varsa)
    metrics["faiss_precision_at_30_avg"] = None
    if faiss is not None and _file_nonempty(FAISS_INDEX):
        try:
            index = faiss.read_index(str(FAISS_INDEX))
            doc_cluster = dict(zip(dfm["doc_id"].astype(int), dfm["cluster"].astype(int)))

            def precision_at_k_for_cluster(cid: int, k: int = 30):
                subset = dfm[dfm["cluster"] == cid]
                topic_doc_ids = subset["doc_id"].astype(int).tolist()
                valid = [i for i in topic_doc_ids if 0 <= i < emb.shape[0]]
                if not valid:
                    return None

                centroid = _l2_normalize(emb[np.array(valid)].mean(axis=0))
                q = _l2_normalize(centroid.astype(np.float32).reshape(1, -1))
                _, ids = index.search(q, k)

                retrieved = [int(i) for i in ids.flatten().tolist() if i != -1]
                if not retrieved:
                    return None

                same = sum(1 for rid in retrieved if doc_cluster.get(rid, None) == cid)
                return same / len(retrieved)

            pvals = []
            for cid in sorted(set(labels_final)):
                p = precision_at_k_for_cluster(int(cid), k=30)
                if p is not None:
                    pvals.append(p)

            metrics["faiss_precision_at_30_avg"] = float(np.mean(pvals)) if pvals else None
        except Exception:
            metrics["faiss_precision_at_30_avg"] = None

    # diske yaz
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return metrics, None


def render_eval_on_main(metrics: dict):
    if not metrics:
        st.info("Metrik bulunamadı.")
        return

    st.subheader("Evaluation (Otomatik)")

    # ✅ Noise yöntemi notu (anasayfaya istenen not)
    st.caption(
        "Noise notu: HDBSCAN ilk aşamada bazı kayıtları -1 (noise) olarak etiketler. "
        "Biz bu projede, bu kayıtların bir kısmını embedding benzerliğine göre ikinci geçişte en yakın kümeye yeniden atarız; "
        "hala güvenle atanamayanlar ise dinamik olarak 'Other/Uncategorized' altında toplanır. "
        "Bu nedenle dashboard’da noise=0 görünebilir; noise etkisi pratikte 'Other' kümesinin büyümesi olarak yansır."
    )

    def card(title, key, fmt="{:.3f}"):
        val = metrics.get(key)
        label, meaning, thr = _interpret_metric(key, val)
        disp = "-" if val is None else (fmt.format(val) if isinstance(val, (int, float)) else str(val))

        st.markdown(
            f"""
<div class="metric-card">
  <div style="font-weight:700; font-size:1.05rem;">{title}</div>
  <div style="font-size:1.6rem; font-weight:800; margin-top:4px;">{disp}</div>
  <div class="small-note"><b>Yorum:</b> {label}</div>
  <div class="small-note" style="margin-top:6px;">{meaning}</div>
  <div class="small-note" style="margin-top:6px;"><i>{thr}</i></div>
</div>
""",
            unsafe_allow_html=True,
        )

    # ✅ SADECE 4 METRİK GÖRÜNECEK
    c1, c2 = st.columns(2)
    with c1:
        card("Silhouette (cosine) ↑", "silhouette_cosine", "{:.3f}")
        card("Coherence (NPMI) ↑", "topic_coherence_npmi_avg", "{:.3f}")
    with c2:
        card("Topic diversity ↑", "topic_diversity", "{:.3f}")
        card("FAISS Precision@30 ↑", "faiss_precision_at_30_avg", "{:.3f}")


# ==============================================================================
# PIPELINE
# ==============================================================================
def run_pipeline():
    clean_previous_analysis()

    scripts = [
        ("src/data_prep.py", "Veri temizleniyor"),
        ("src/embeddings.py", "Embedding uretiliyor"),
        ("src/topic_discovery.py", "Topic discovery"),
        ("src/build_faiss_index.py", "Faiss index"),
        ("src/root_cause_rag_faiss.py", "Root cause analizi"),
    ]

    env = os.environ.copy()
    env["OPENAI_API_KEY"] = OPENAI_API_KEY_FIXED

    progress_bar = st.progress(0.0)
    status_text = st.empty()

    for i, (script_path, message) in enumerate(scripts):
        status_text.text(message)
        full_path = str(BASE_DIR / script_path)

        result = subprocess.run(
            [sys.executable, full_path],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            env=env,
        )

        with st.expander(f"Log: {script_path}", expanded=False):
            st.text("STDOUT")
            st.code(result.stdout if result.stdout else "bos")
            st.text("STDERR")
            st.code(result.stderr if result.stderr else "bos")

        if result.returncode != 0:
            st.session_state.last_error = f"Script durdu: {script_path}"
            st.session_state.analysis_ready = False
            return False

        progress_bar.progress((i + 1) / len(scripts))

    st.session_state.analysis_ready = outputs_exist()
    st.session_state.last_error = "" if st.session_state.analysis_ready else "Pipeline bitti ama output bulunamadi"

    # pipeline başarılıysa evaluation otomatik
    if st.session_state.analysis_ready:
        metrics, err = compute_eval_metrics()
        st.session_state.eval_metrics = metrics
        st.session_state.eval_error = err or ""
    else:
        st.session_state.eval_metrics = None
        st.session_state.eval_error = ""

    st.session_state.run_id += 1
    st.cache_data.clear()

    return st.session_state.analysis_ready


# ==============================================================================
# DATA LOADER
# ==============================================================================
@st.cache_data
def load_data(run_id: int):
    if _file_nonempty(EVAL_FILE):
        df = _safe_read_csv(EVAL_FILE)
        evaluated = True
    elif _file_nonempty(ROOT_CAUSE_FILE):
        df = _safe_read_csv(ROOT_CAUSE_FILE)
        evaluated = False
    else:
        return None, False

    if df is None:
        return None, False

    df = _clean_columns(df)

    if "num_items" in df.columns and "size" not in df.columns:
        df = df.rename(columns={"num_items": "size"})
    if "size" not in df.columns:
        df["size"] = 0

    if "cluster" not in df.columns:
        return None, evaluated

    if "keywords" not in df.columns:
        for alt in ["top_keywords", "label_keywords", "short_keywords"]:
            if alt in df.columns:
                df["keywords"] = df[alt]
                break
    if "keywords" not in df.columns:
        df["keywords"] = ""

    def shorten_kw(kw_str, n=3):
        if pd.isna(kw_str):
            return ""
        parts = [p.strip() for p in str(kw_str).split(",") if p.strip()]
        return ", ".join(parts[:n])

    df["short_keywords"] = df["keywords"].apply(lambda x: shorten_kw(x, n=3))

    other_id = read_other_id()

    def make_label(row):
        cid = row["cluster"]
        sk = row.get("short_keywords", "")
        if other_id is not None and int(cid) == int(other_id):
            base = "Other / Uncategorized"
            return f"{base}: {sk}" if sk else base
        return f"Konu {cid}: {sk}" if sk else f"Konu {cid}"

    df["cluster_label"] = df.apply(make_label, axis=1)

    return df, evaluated


def parse_root_causes(text):
    if pd.isna(text):
        return []
    clean_text = str(text).replace("ROOT CAUSES:", "").strip()
    items = re.split(r"\n\d+[\).]\s*", clean_text)
    parsed_items = []
    for item in items:
        item = item.strip()
        if not item:
            continue
        parts = re.split(r"—|-", item)
        if len(parts) >= 3:
            title, share = parts[0].strip(), parts[-1].strip()
            desc = " ".join(parts[1:-1]).strip()
        elif len(parts) == 2:
            title, desc, share = parts[0].strip(), parts[1].strip(), "??"
        else:
            title, desc, share = "Tespit", item, ""
        parsed_items.append({"title": title, "desc": desc, "share": share})
    return parsed_items


# ==============================================================================
# MAIN
# ==============================================================================
def main():
    st.sidebar.title("Navigasyon")
    page = st.sidebar.radio("Git", ["Veri Yukleme", "Dashboard", "Detay"])
    st.sidebar.markdown("---")

    st.sidebar.text(f"EVAL: {str(_file_nonempty(EVAL_FILE))}")
    st.sidebar.text(f"ROOT: {str(_file_nonempty(ROOT_CAUSE_FILE))}")
    st.sidebar.text(f"run_id: {st.session_state.run_id}")

    other_id = read_other_id()
    if other_id is not None:
        st.sidebar.text(f"Other ID: {other_id}")

    df, _ = load_data(st.session_state.run_id)

    if df is not None:
        try:
            st.sidebar.text(f"Toplam sikayet: {int(df['size'].sum())}")
            st.sidebar.text(f"Konu sayisi: {len(df)}")
        except Exception:
            pass
    else:
        if outputs_exist():
            st.sidebar.text("Output var ama data yuklenemedi")
        else:
            st.sidebar.text("Output yok")

    # -----------------------------
    # Veri Yukleme
    # -----------------------------
    if page == "Veri Yukleme":
        st.title("Yeni Analiz")

        uploaded_file = st.file_uploader("CSV yukle", type=["csv"])
        if st.button("Analizi baslat", type="primary"):
            if not uploaded_file:
                st.warning("CSV yuklenmedi")
                return

            save_uploaded_file(uploaded_file)

            with st.status("Pipeline calisiyor", expanded=True):
                ok = run_pipeline()

            if ok:
                st.success("Analiz tamamlandi. Dashboard sayfasina gec.")

                if st.session_state.eval_error:
                    st.warning(f"Evaluation hesaplanamadı: {st.session_state.eval_error}")
                else:
                    render_eval_on_main(st.session_state.eval_metrics)
            else:
                st.error(st.session_state.last_error if st.session_state.last_error else "Analiz tamamlanamadi")
        else:
            if st.session_state.eval_metrics:
                st.caption("Son çalıştırmanın evaluation metrikleri:")
                render_eval_on_main(st.session_state.eval_metrics)

    # -----------------------------
    # Dashboard
    # -----------------------------
    elif page == "Dashboard":
        st.title("Sikayet Konulari")

        if df is None:
            if outputs_exist():
                st.error("Output dosyasi var ama beklenen kolonlar okunamadi. Loglarda root_cause_output.csv kolonlarini kontrol et.")
            else:
                st.warning("Once analiz yap.")
            return

        df_sorted = df.sort_values("size", ascending=True).reset_index(drop=True)

        fig = px.bar(
            df_sorted,
            y="cluster_label",
            x="size",
            orientation="h",
            text="keywords",
            hover_data=["keywords", "short_keywords", "cluster"],
            labels={"size": "Sikayet Sayisi", "cluster_label": "Konu"},
            height=750,
        )
        fig.update_layout(clickmode="event+select")
        fig.update_traces(textposition="inside", insidetextanchor="start")

        event = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points")

        if event and len(event.selection.get("points", [])) > 0:
            point_index = event.selection["points"][0]["point_index"]
            selected_row = df_sorted.iloc[point_index]
            st.session_state.selected_cluster = int(selected_row["cluster"])
        else:
            selected_row = None
            if st.session_state.selected_cluster is not None:
                tmp = df[df["cluster"] == st.session_state.selected_cluster]
                if len(tmp) > 0:
                    selected_row = tmp.iloc[0]

        st.caption(f"Grafikte toplam şikayet (sum of sizes): {int(df['size'].sum())}")

        if selected_row is not None:
            st.divider()
            st.subheader(selected_row["cluster_label"])

            c1, c2 = st.columns([1, 2])
            with c1:
                st.text(f"Sikayet sayisi: {int(selected_row['size'])}")
                st.markdown("**Tüm keywordler**")
                st.code(str(selected_row.get("keywords", "")))

            with c2:
                root_causes = parse_root_causes(selected_row.get("root_cause_analysis") or selected_row.get("root_cause"))
                if not root_causes:
                    st.text("Kok neden metni yok veya parse edilemedi")
                for rc in root_causes:
                    st.markdown(
                        f"<div class='root-cause-card'><b>{rc['title']}</b>"
                        f"<span style='float:right;color:gray'>{rc['share']}</span>"
                        f"<p>{rc['desc']}</p></div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.text("Grafikten bir konu sec")

    # -----------------------------
    # Detay
    # -----------------------------
    elif page == "Detay":
        st.title("Detayli Analiz")

        if df is None:
            if outputs_exist():
                st.error("Output var ama data yuklenemedi. Output CSV kolonlarini kontrol et.")
            else:
                st.warning("Once analiz yap.")
            return

        selected_id = st.selectbox(
            "Konu sec",
            df["cluster"].unique(),
            format_func=lambda x: f"{df[df['cluster'] == x]['cluster_label'].values[0]} ({int(df[df['cluster'] == x]['size'].values[0])} sikayet)",
        )

        row = df[df["cluster"] == selected_id].iloc[0]
        col1, col2 = st.columns([1, 2])

        with col1:
            st.metric("Hacim", int(row["size"]))
            st.markdown("Anahtar Kelimeler")
            for k in str(row.get("keywords", "")).split(","):
                kk = k.strip()
                if kk:
                    st.code(kk)

        with col2:
            st.markdown("Kok Nedenler")
            root_causes = parse_root_causes(row.get("root_cause_analysis") or row.get("root_cause"))
            if not root_causes:
                st.text("Kok neden metni yok veya parse edilemedi")
            for rc in root_causes:
                st.markdown(
                    f"<div class='root-cause-card'><b>{rc['title']}</b>"
                    f"<span style='float:right;color:gray'>{rc['share']}</span>"
                    f"<p>{rc['desc']}</p></div>",
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
