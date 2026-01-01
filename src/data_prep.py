# src/data_prep.py
"""
NLP Complaint Project - Data Preparation Script (Robust)

- Raw CSV'yi en iyi delimiter ile okumaya calisir (sep=None + alternatifler)
- Sadece gerekli olursa (satir sonu ;;;;;;) temizler
- Eger delimiter ';' secilip satirlar tek kolona paketlenmisse (author,posted_on,rating,text),
  bu kolonu tekrar 4 alana ayirir
- Text kolonunu otomatik bulur
- Temel temizlik + duplicate temizligi
- data/processed/complaints_clean.csv olarak kaydeder

Not:
- Print'lerde unicode/emoji yok (Windows cp1254 uyumlu)
"""

import os
import re
import csv
import io
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# =========================
# PATH
# =========================
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Sadece satir sonunda ;;;;;; varsa temizle
TRAILING_SEMI_RE = re.compile(r";{3,}\s*$")

EXPECTED_COLS = ["author", "posted_on", "rating", "text"]

# =========================
# HELPERS
# =========================

def find_raw_csv() -> Path:
    csv_files = list(RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"data/raw klasorunde CSV yok: {RAW_DIR}")
    csv_files.sort()
    print(f"[INFO] Kullanilan CSV: {csv_files[0].name}")
    return csv_files[0]


def maybe_strip_trailing_semis(raw_text: str) -> str:
    """
    Sadece satir sonunda 3+ tane ; varsa temizler.
    Metin icindeki ; karakterlerine dokunmaz.
    """
    lines = raw_text.splitlines()
    # hizli tespit
    has_trailing = any(TRAILING_SEMI_RE.search(line) for line in lines[:2000])  # ilk 2000 satira bak
    if not has_trailing:
        return raw_text

    cleaned = []
    for line in lines:
        cleaned.append(TRAILING_SEMI_RE.sub("", line))
    return "\n".join(cleaned)


def detect_text_column(df: pd.DataFrame) -> str:
    lower_cols = {c: str(c).lower().strip() for c in df.columns}
    name_candidates = ["text", "complaint", "review", "comment", "body", "content"]

    for col in df.columns:
        col_l = lower_cols.get(col, "")
        for token in name_candidates:
            if token in col_l:
                print(f"[INFO] Text kolonu (isim): {col}")
                return col

    object_cols = [c for c in df.columns if df[c].dtype == "object"]

    length_map = {}
    for col in object_cols:
        series = df[col].dropna().astype(str)
        if len(series) == 0:
            continue
        length_map[col] = series.str.len().mean()

    if not length_map:
        raise ValueError("String kolon bulunamadi (text tespiti basarisiz)")

    best_col = max(length_map, key=length_map.get)
    print(f"[INFO] Text kolonu (uzunluk): {best_col}")
    return best_col


def parse_packed_line_to_4cols(line: str):
    """
    delimiter ';' ile okununca satirlar bazen tek kolon icinde
    author,posted_on,rating,text formatinda kalabiliyor.
    Bu fonksiyon o satiri 4 alana ayirmaya calisir.

    CSV bozuk olabildigi icin:
    - once trailing semis yok sayilmali (zaten upstream temizliyor)
    - alan basinda ,'""' gibi durumlari yumusatmaya calisir
    - yine olmazsa fallback: text olarak komple satiri dondurur
    """
    s = str(line).strip()
    if not s:
        return ["", "", "", ""]

    # Bu dataset'te alan baslangicinda ,"" sık geliyor (""Nov. 22, 2016"")
    # Sadece alan baslangici (virgulden sonra) icin yumuşat:
    s = re.sub(r',""', ',"', s)
    # alan bitisi (virgulden hemen once) icin yumuşat:
    s = re.sub(r'""(?=,)', '"', s)
    # satir sonu
    s = re.sub(r'""\s*$', '"', s)

    try:
        parts = next(csv.reader([s], delimiter=",", quotechar='"', doublequote=True))
    except Exception:
        return ["", "", "", s]

    if len(parts) < 4:
        return ["", "", "", s]

    if len(parts) > 4:
        parts = parts[:3] + [",".join(parts[3:])]

    return parts


def unpack_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    """
    Eger df tek kolondan ibaretse ve header 'author,posted_on,rating,text' gibi gorunuyorsa
    bu kolonu 4 alana ac.
    """
    if df.shape[1] != 1:
        return df

    only_col = df.columns[0]
    header = str(only_col).strip().lower().replace(" ", "")
    # ör: "author,posted_on,rating,text"
    if "author,posted_on,rating,text" not in header and "rating,text" not in header:
        return df

    # Tek kolonun adini "packed" yapip veriyi ac
    series = df.iloc[:, 0].astype(str)
    parsed = series.apply(parse_packed_line_to_4cols)

    out = pd.DataFrame(parsed.tolist(), columns=EXPECTED_COLS)

    # rating'i numeric'e cevirmeye calis (opsiyonel)
    if "rating" in out.columns:
        out["rating"] = pd.to_numeric(out["rating"], errors="coerce")

    return out


# =========================
# LOAD RAW
# =========================

def load_raw_data() -> pd.DataFrame:
    raw_path = find_raw_csv()
    print(f"[INFO] CSV okunuyor: {raw_path}")

    # raw text oku, gerekirse satir sonu ;;;;; temizle
    with open(raw_path, "r", encoding="utf-8", errors="replace") as f:
        raw_text = f.read()

    fixed_text = maybe_strip_trailing_semis(raw_text)

    df = None
    best_delim = None
    best_rows = -1

    # 1) otomatik delimiter
    try:
        df_auto = pd.read_csv(
            io.StringIO(fixed_text),
            sep=None,
            engine="python",
            on_bad_lines="skip"
        )
        if df_auto is not None and df_auto.shape[0] > best_rows:
            df = df_auto
            best_rows = df_auto.shape[0]
            best_delim = "auto"
    except Exception:
        pass

    # 2) aday delimiterlar
    for delim in [",", ";", "\t", "|"]:
        try:
            df_try = pd.read_csv(
                io.StringIO(fixed_text),
                sep=delim,
                engine="python",
                on_bad_lines="skip"
            )
            if df_try is not None and df_try.shape[0] > best_rows:
                df = df_try
                best_rows = df_try.shape[0]
                best_delim = delim
        except Exception:
            continue

    if df is None:
        raise RuntimeError("CSV okunamadi (hicbir delimiter ile)")

    # Kolon isimlerinde kalan ;;;; temizle (text;;;;;;;; -> text)
    df.columns = [str(c).split(";")[0].strip() for c in df.columns]

    print(f"[INFO] En iyi delimiter: {best_delim}")
    print(f"[INFO] Okunan satir: {best_rows}")
    print(f"[INFO] Kolonlar: {df.columns.tolist()}")

    # delimiter ';' yuzunden paketlenmisse ac
    df = unpack_if_needed(df)

    # gereksiz Unnamed kolonlarini at
    valid_cols = [c for c in df.columns if "unnamed" not in str(c).lower() and str(c).strip() != ""]
    df = df[valid_cols].copy()

    return df


# =========================
# CLEANING
# =========================

def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Ham veri bos")

    # eger unpack olduyse text kolonu 'text' olur, degilse tespit et
    text_col = "text" if "text" in df.columns else detect_text_column(df)

    df = df.copy()

    df.loc[:, text_col] = df[text_col].astype(str)
    df.loc[:, text_col] = df[text_col].replace(["nan", "None", ""], np.nan)

    before = df.shape[0]
    df = df.dropna(subset=[text_col])
    after = df.shape[0]
    print(f"[INFO] Bos text silindi: {before - after}")

    df.loc[:, "text_raw"] = df[text_col]

    def clean_text(s: str) -> str:
        s = str(s).replace("\n", " ").replace("\r", " ")
        s = re.sub(r"\s+", " ", s)
        return s.strip().lower()

    df.loc[:, "text_clean"] = df[text_col].apply(clean_text)

    # Eski koduna benzer: 5 karakterden kisa olanlari at
    before_len = df.shape[0]
    df = df[df["text_clean"].str.len() > 5]
    after_len = df.shape[0]
    print(f"[INFO] Cok kisa metin silindi: {before_len - after_len}")

    before_dup = df.shape[0]
    df = df.drop_duplicates(subset=["text_clean"])
    after_dup = df.shape[0]
    print(f"[INFO] Duplicate silindi: {before_dup - after_dup}")

    print(f"[INFO] Temizlik sonrasi satir: {df.shape[0]}")
    return df


# =========================
# SAVE
# =========================

def save_clean_data(df: pd.DataFrame) -> Path:
    output_path = PROCESSED_DIR / "complaints_clean.csv"
    if df.empty:
        raise RuntimeError("Temiz veri bos, kaydedilemedi")

    # embeddings.py icin guvenli kolon seti
    keep_cols = []
    for c in ["author", "posted_on", "rating"]:
        if c in df.columns:
            keep_cols.append(c)
    keep_cols += ["text_raw", "text_clean"]

    out_df = df[keep_cols].copy()

    out_df.to_csv(output_path, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    print(f"[INFO] Temiz veri kaydedildi: {output_path}")
    print(f"[INFO] Kullanilabilir satir sayisi: {out_df.shape[0]}")
    return output_path


# =========================
# MAIN
# =========================

def main():
    print("=== DATA PREP BASLADI ===")
    df_raw = load_raw_data()
    df_clean = basic_cleaning(df_raw)
    save_clean_data(df_clean)
    print("=== DATA PREP TAMAMLANDI ===")

if __name__ == "__main__":
    main()
