# src/embeddings.py
import os
import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# === YOL AYARLARI ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(BASE_DIR, "data", "processed", "complaints_clean.csv")
EMB_DIR = os.path.join(BASE_DIR, "data", "embeddings")

EMB_NPY_PATH = os.path.join(EMB_DIR, "complaints_embeddings.npy")
META_CSV_PATH = os.path.join(EMB_DIR, "complaints_metadata.csv")


# =========================================================
# TEXT SANITIZATION (domain-agnostic)
# =========================================================
MONTHS = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)"
DATE_PATTERNS = [
    rf"\b{MONTHS}\.?\s+\d{{1,2}},?\s+\d{{4}}\b",   # nov. 22, 2016 / nov 22 2016
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",         # 11/22/2016
    r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",           # 2016-11-22
]

HEADER_HINT_RE = re.compile(
    r'^\s*[^,]{2,80}\s+of\s+[^,]{2,80},\s*[a-z]{2}\s*,\s*"?[^"]{3,25}"?\s*,\s*\d\s*,\s*',
    flags=re.IGNORECASE
)

WHITESPACE_RE = re.compile(r"\s+")
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
PHONE_RE = re.compile(r"\b(?:\+?\d[\d\s\-\(\)]{7,}\d)\b")
NUM_LONG_RE = re.compile(r"\b\d{6,}\b")  # account-like long numbers


def sanitize_text_for_embedding(text: str) -> str:
    """
    Amac: metin icindeki kisi adi/yer/tarih METADATA gibi kisimlari minimize etmek.
    Domain-agnostic kalsin diye agresif NER yapmiyoruz, sadece tipik metadata patternlerini kirpiyoruz.
    """
    if text is None:
        return ""
    t = str(text).strip()
    if not t:
        return ""

    # 1) Dataset-header kirpma
    t = HEADER_HINT_RE.sub("", t)

    # 2) PII / metadata benzeri patternler
    t = EMAIL_RE.sub(" ", t)
    t = PHONE_RE.sub(" ", t)
    t = NUM_LONG_RE.sub(" ", t)

    # 3) Tarih benzeri patternler
    for dp in DATE_PATTERNS:
        t = re.sub(dp, " ", t, flags=re.IGNORECASE)

    # 4) Fazla tirnak vs
    t = t.replace('""', '"').replace("\n", " ").replace("\r", " ")
    t = re.sub(r"[“”]", '"', t)

    # 5) whitespace normalize
    t = WHITESPACE_RE.sub(" ", t).strip()
    return t


def load_clean_data(path: str) -> pd.DataFrame:
    """Temizlenmis complaint datasini yukler ve model-input alanini hazirlar."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Temiz data dosyasi bulunamadi: {path}")

    print(f"[INFO] Temiz data yukleniyor: {path}")
    df = pd.read_csv(path)

    print("\n--- CLEAN DATA INFO (HAM) ---")
    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(df.head(3))
    print("-----------------------------\n")

    if "text_clean" not in df.columns:
        raise ValueError(
            "Beklenen 'text_clean' kolonu bulunamadi! "
            f"Mevcut kolonlar: {df.columns.tolist()}"
        )

    keep_cols = []
    for col in ["author", "posted_on", "rating", "text_clean"]:
        if col in df.columns:
            keep_cols.append(col)

    df = df[keep_cols].copy()

    # NaN / bos / sadece bosluk olan textleri at
    before = len(df)
    df = df.dropna(subset=["text_clean"])
    df = df[df["text_clean"].astype(str).str.strip() != ""]
    after_nan = len(df)

    # Duplicate textleri at
    df = df.drop_duplicates(subset=["text_clean"])
    after_dup = len(df)

    # doc_id
    df = df.reset_index(drop=True)
    df["doc_id"] = df.index

    # Embedding icin kullanilacak temiz metin alani
    df["text_for_model"] = df["text_clean"].apply(sanitize_text_for_embedding)

    # text_for_model bos kalanlari at
    before_model = len(df)
    df = df[df["text_for_model"].astype(str).str.strip() != ""]
    after_model = len(df)

    print("[INFO] Satir sayilari:")
    print(f"  - Baslangic                 : {before}")
    print(f"  - NaN / bos text sonrasi    : {after_nan}")
    print(f"  - Duplicates sonrasi        : {after_dup}")
    print(f"  - Model text boslar elendi  : {before_model - after_model}")
    print(f"  - Final (embedding)         : {after_model}")

    cols_order = ["doc_id"] + [c for c in keep_cols if c != "text_clean"] + ["text_clean", "text_for_model"]
    df = df[cols_order]

    print("\n--- MODEL INPUT OZETI ---")
    print(f"Shape (son): {df.shape}")
    print(df.head(3))
    print("--------------------------\n")

    return df


def create_embeddings(df: pd.DataFrame) -> np.ndarray:
    """Sentence-Transformers ile text_for_model kolonundan embedding uretir."""
    print("[INFO] SentenceTransformer modeli yukleniyor (all-MiniLM-L6-v2)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = df["text_for_model"].astype(str).tolist()
    print(f"[INFO] Embedding uretilecek dokuman sayisi: {len(texts)}")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # cosine icin iyi
    )

    print(f"[INFO] Embedding matrisi shape: {embeddings.shape}")
    return embeddings


def save_outputs(df: pd.DataFrame, embeddings: np.ndarray):
    """Embedding ve metadata dosyalarini kaydeder."""
    os.makedirs(EMB_DIR, exist_ok=True)

    np.save(EMB_NPY_PATH, embeddings)
    print(f"[SAVE] Embeddings numpy dosyasi kaydedildi: {EMB_NPY_PATH}")

    # Metadata: text_clean + text_for_model ikisini de sakla (debug icin cok iyi)
    meta_cols = ["doc_id"]
    for c in ["author", "posted_on", "rating", "text_clean", "text_for_model"]:
        if c in df.columns:
            meta_cols.append(c)

    meta_df = df[meta_cols].copy()
    meta_df.to_csv(META_CSV_PATH, index=False)
    print(f"[SAVE] Metadata CSV kaydedildi: {META_CSV_PATH}")

    print("\n[SUMMARY]")
    print(f"  Kullanilabilir satir sayisi  : {len(meta_df)}")
    print(f"  Embedding boyutu             : {embeddings.shape[1]}")
    print("  (doc_id ile metadata eslesiyor.)")


def main():
    print("=== EMBEDDING PIPELINE BASLIYOR ===")
    df = load_clean_data(INPUT_FILE)
    embeddings = create_embeddings(df)
    save_outputs(df, embeddings)
    # HATA VEREN YESIL TIK EMOJISI KALDIRILDI
    print("\n=== TAMAMLANDI ===")


if __name__ == "__main__":
    main()