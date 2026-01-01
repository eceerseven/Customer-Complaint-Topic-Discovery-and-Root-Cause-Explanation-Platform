# Customer Complaint Topic Discovery and Root Cause Explanation Platform

Gebze Teknik Üniversitesi Yapay Zeka Yüksek Lisans Programı Kapsamında NLP dersi için dönem projesi olarak hazırlanmıştır.
Streamlit tabanlı bir platform: CSV olarak yüklenen müşteri şikayetlerini temizler, embedding üretir, topic discovery (UMAP + HDBSCAN) ile kümeler çıkarır, FAISS ile kanıt metinleri toparlar ve OpenAI üzerinden her küme için **kök neden (root cause)** açıklamaları üretir. Sonuçları dashboard’da görselleştirir ve otomatik metrikleri (Silhouette, Coherence, Topic Diversity, FAISS Precision@30) gösterir.

---

## Özellikler
- ✅ CSV yükleme ve uçtan uca pipeline çalıştırma
- ✅ Topic discovery: UMAP + HDBSCAN
- ✅ FAISS index ile kanıt (evidence) retrieval
- ✅ LLM ile kök neden analizi (3–5 root cause)
- ✅ Dashboard: konu hacimleri, keywordler, root-cause kartları
- ✅ Otomatik evaluation metrikleri:
  - Silhouette (cosine)
  - Topic Coherence (NPMI)
  - Topic Diversity
  - FAISS Precision@30 (FAISS yüklüyse)

---

## Proje Yapısı (Önerilen)
```
project-root/
  src/
    app.py
    data_prep.py
    embeddings.py
    topic_discovery.py
    build_faiss_index.py
    root_cause_rag_faiss.py
  requirements.txt
  .gitignore
  README.md
```

> Not: `data/` klasörü pipeline çıktılarıyla otomatik oluşur; GitHub’a eklenmesi önerilmez.

---

## Kurulum

### 1) Sanal ortam (önerilir)
Windows PowerShell:
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Mac/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Paketler
```bash
pip install -r requirements.txt
```

---

## OpenAI API Key
Bu repo, güvenlik için örnek/placeholder key ile gelir.

### Seçenek A (kolay): app.py içinden gir
`src/app.py` dosyasında şunu güncelle:
```py
OPENAI_API_KEY_FIXED = "API KEY BURAYA"
```

### Seçenek B (önerilen): Environment variable ile
PowerShell:
```bash
setx OPENAI_API_KEY "YOUR_KEY"
```
Terminali kapatıp açtıktan sonra çalıştır.

> Önemli: `src/root_cause_rag_faiss.py` içinde `os.environ["OPENAI_API_KEY"] = "API KEY BURAYA"` satırı varsa,
> bu satır environment’dan gelen key’i ezebilir. Bu satırı kaldırmanız veya sadece env boşsa set edecek şekilde düzenlemeniz önerilir.

---

## Çalıştırma
Proje kök dizininde:
```bash
streamlit run src/app.py
```

Streamlit komutu tanınmazsa:
```bash
python -m streamlit run src/app.py
```

---

## Pipeline Akışı (Sıralı)
`src/app.py` içindeki pipeline şu scriptleri sırayla çalıştırır:

1. `src/data_prep.py`  
   - Ham CSV temizleme, kolon normalize, text cleaning
2. `src/embeddings.py`  
   - SentenceTransformer ile embedding üretimi
3. `src/topic_discovery.py`  
   - UMAP + HDBSCAN ile cluster ataması ve özet
4. `src/build_faiss_index.py`  
   - FAISS index oluşturma (varsa yükler)
5. `src/root_cause_rag_faiss.py`  
   - Her cluster için evidence retrieval + LLM root cause üretimi

---

## Girdi Formatı (CSV)
Uygulama, “şikayet metni” içeren bir kolon bekler.  
Pipeline içinde farklı isimler desteklenebilir (örnekler):
- `text_clean`
- `text`
- `complaint_text`
- `message`
- `content`

> Eğer kendi CSV’inizde kolon adı farklıysa, ilgili scriptlerde (özellikle `data_prep.py` / `embeddings.py`) map/rename ekleyebilirsiniz.

---

## Üretilen Çıktılar (data/)
Pipeline çalışınca aşağıdaki klasörler oluşur:

- `data/embeddings/`
  - `complaints_embeddings.npy`
  - `complaints_metadata.csv`
  - (opsiyonel) `complaints_faiss.index`
- `data/topics/`
  - `cluster_assignments.csv`
  - `cluster_summary.csv`
  - `other_topic_id.txt` (varsa)
- `data/root_cause/`
  - `root_cause_output.csv`
  - (opsiyonel) `root_cause_output_evaluated.csv`
- `data/eval/`
  - `metrics.json`

---

## Evaluation Notu (Noise / Other)
HDBSCAN ilk aşamada bazı kayıtları `-1` (noise) olarak işaretleyebilir.
Bu projede bu kayıtların bir kısmı embedding benzerliğiyle yeniden atanır; güvenle atanamayanlar dinamik olarak **Other/Uncategorized** altında toplanır.
Bu yüzden dashboard’da noise=0 görünebilir; etkisi genelde **Other** kümesinin büyümesi olarak yansır.

---

## Sık Karşılaşılan Sorunlar

### 1) `ModuleNotFoundError: faiss`
FAISS opsiyoneldir. İstersen kur:
```bash
pip install faiss-cpu
```
Windows’ta sorun çıkarsa FAISS’i kaldırıp pipeline’ı FAISS’siz koşabilir (Precision@30 metrikleri boş kalır).

### 2) `OPENAI_API_KEY bulunamadı`
Key’i `src/app.py` içine gir veya environment variable olarak set et.

### 3) `KeyError: text_clean`
Metadata dosyanızda `text_clean` kolonu yoksa alternatif kolon adlarından biri kullanılmalıdır.
Uygulama bazı alternatifleri otomatik arar; yine de yoksa `complaints_metadata.csv` kolonlarını kontrol edin.



---

## İletişim 
e.erseven2025@gtu.edu.tr
