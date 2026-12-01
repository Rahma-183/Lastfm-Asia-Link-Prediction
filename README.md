# Penerapan Link Prediction pada Graf Sosial LastFM Asia Menggunakan Metode Heuristik Graph dan Machine Learning

Proyek **Data Mining & Graph Machine Learning** menggunakan dataset **LastFM Asia Social Network** (`7.624` pengguna, `27.806` koneksi saling mengikuti/*mutual follow*, `7.842` fitur artis musik, dan `18` kode negara Asia).

Seluruh analisis, pemodelan (`Random Forest` & `Logistic Regression`), dan evaluasi terdokumentasi di [`LP_LastFM_Graph_Mining.ipynb`](LP_LastFM_Graph_Mining.ipynb), serta dilengkapi aplikasi web interaktif.

---

## Fitur Utama & Metodologi

1. **Eksplorasi Graf & Homophily (`87,39%`):**
   - Graf LastFM Asia bersifat sangat *sparse* (`density = 0,000957`, `transitivity = 0,1786`) dengan rata-rata derajat pertemanan `7,29`.
   - Sebanyak `24.299` dari `27.806` koneksi (**87,39%**) terjadi antar pengguna dari negara yang sama (*homophily*), sehingga kesamaan negara menjadi sinyal penting dalam prediksi koneksi.

2. **Split Induktif Bebas *Data Leakage*:**
   - Edge graf dibagi `80%` latih (`pos_train`) dan `20%` uji (`pos_test`).
   - Pada tahap pelatihan, graf struktur (`G_msg`, `70%` edge latih) dipisahkan dari pasangan supervisi (`pos_sup`, `30%`) agar fitur global (*Louvain*, *PageRank*, *Spectral Embeddings*) tidak menghafal label latih.
   - Sampel negatif latih memadukan pasangan acak (`65%`) dan *2-hop hard negatives* (`35%`).

3. **Rekayasa 16 Fitur Multi-Sinyal (5 Kelompok):**
   - **Topologi Lokal:** `CN`, `JC`, `AA`, `PA`, `RA`
   - **Sentralitas & Jalur:** `Deg_Min`, `Deg_Max`, `PR_Prod` (*PageRank*), `Shortest_Path_Inv` (`igraph` BFS)
   - **Konten Artis (*Sparse CSR*):** `Artist_Cosine_Sim`, `Artist_Jaccard`, `Shared_Artists`
   - **Homophily & Komunitas:** `Same_Country`, `Same_Community` (deteksi komunitas **Louvain**)
   - **Spectral Graph Embeddings (NetMF-SVD 32-dimensi):** `Embed_Cosine`, `Embed_Dot`

---

## Ringkasan Hasil Evaluasi

### 1. Performa `Random Forest` vs `Logistic Regression` di Berbagai Skenario

| Model | Skenario | AUC-ROC | Avg Precision | Precision | Recall | F1-Score |
|---|---|---:|---:|---:|---:|---:|
| **`Random Forest`** | Balanced (1:1) | **0,9382** | 0,9112 | 0,8826 | **0,8822** | **0,8824** |
| `Logistic Regression` | Balanced (1:1) | 0,9325 | **0,9258** | **0,9035** | 0,8166 | 0,8579 |
| **`Random Forest`** | Imbalanced (1:10) | **0,9398** | 0,5361 | 0,4313 | **0,8822** | 0,5793 |
| `Logistic Regression` | Imbalanced (1:10) | 0,9330 | **0,6295** | **0,4865** | 0,8166 | **0,6097** |
| **`Random Forest`** | Hard Negatives (2-Hop) | **0,7992** | **0,8187** | **0,6111** | **0,8822** | **0,7220** |
| `Logistic Regression` | Hard Negatives (2-Hop) | 0,7299 | 0,7224 | 0,6100 | 0,8166 | 0,6983 |

![Perbandingan Model](reports/figures/model_comparison_scenarios.png)

### 2. Ablation Study 5 Tahap (*Random Forest*)

| Tahap Penambahan Fitur | Jumlah Fitur | AUC Balanced (1:1) | AUC Hard Neg (2-Hop) | AP Hard Neg (2-Hop) |
|---|---:|---:|---:|---:|
| 1. Topologi Lokal (`CN, JC, AA, PA, RA`) | 5 | 0,7934 | 0,6324 | 0,6517 |
| 2. + Konten Artis (`Cosine, Jaccard, Shared`) | 8 | 0,8841 | 0,7428 | 0,7499 |
| 3. + Homophily Negara (`Same_Country`) | 9 | 0,9307 | 0,7918 | 0,8033 |
| 4. + Komunitas, PageRank & Shortest Path | 14 | **0,9416** | **0,8001** | 0,8138 |
| 5. + Spectral Embeddings (Full) | 16 | 0,9382 | 0,7992 | **0,8187** |

![Ablation Study](reports/figures/ablation_study.png)

### 3. Evaluasi Sistem Rekomendasi Top-K per User (300 User Uji, 100 Kandidat/User)

| Model | Hits@5 | Hits@10 | Precision@10 | MRR | NDCG@10 |
|---|---:|---:|---:|---:|---:|
| **`Random Forest`** | 0,6633 | **0,8267** | **0,1463** | **0,4761** | **0,4630** |
| `Logistic Regression` | **0,6800** | 0,8133 | 0,1397 | 0,4680 | 0,4414 |

![Ranking Top-K](reports/figures/topk_ranking.png)

### 4. Interpretabilitas Fitur & Segmen Lintas Negara

- **Fitur Paling Berpengaruh (*Permutation Importance — Random Forest*):** `Same_Country` (`0,0941`), `Artist_Cosine_Sim` (`0,0419`), `Embed_Cosine` (`0,0247`), `PR_Prod` (`0,0188`), dan `Embed_Dot` (`0,0150`).
- **Rekomendasi Lintas Negara (`Same_Country = 0`, 685 link positif uji):** `Random Forest` mencapai **`AUC = 0,9135`**, **`Recall = 0,5942`**, dan **`F1 = 0,6349`**, jauh mengungguli `Logistic Regression` (`AUC = 0,8315`, `Recall = 0,2803`, `F1 = 0,4133`) karena mampu menangkap interaksi non-linear antara kesamaan musik dan struktur graf meskipun berbeda negara.

![Feature Importance](reports/figures/feature_importance.png)

---

## Struktur Proyek

```text
├── LP_LastFM_Graph_Mining.ipynb    # Notebook utama (EDA, 16 fitur, RF & LR, evaluasi & ekspor web)
├── dataset/                        # Dataset LastFM Asia (edges, targets, features JSON)
├── api/
│   └── index.py                    # Backend Python Serverless (FastAPI) untuk Vercel
├── public/
│   ├── index.html                  # Antarmuka Web Interaktif (Dark & Light Mode)
│   ├── styles.css
│   └── app.js
├── web_data/
│   └── app_data.json               # Artefak ringan model & metrik hasil ekspor notebook
├── reports/figures/                # Grafik evaluasi untuk dokumentasi GitHub
├── vercel.json                     # Konfigurasi routing & bundle Vercel
├── requirements.txt                # Dependensi runtime ringan untuk Vercel (FastAPI & Uvicorn)
├── requirements-notebook.txt       # Dependensi lengkap untuk menjalankan notebook
└── README.md                       # Dokumentasi proyek (Bahasa Indonesia)
```

---

## Cara Menjalankan Secara Lokal

### 1. Menjalankan Aplikasi Web
```bash
pip install -r requirements.txt
uvicorn api.index:app --reload --port 8000
```
Buka `http://localhost:8000` di browser untuk mencoba dashboard interaktif (tersedia tombol **Mode Terang / Mode Gelap** di pojok kanan atas).

### 2. Menjalankan Ulang Notebook
```bash
pip install -r requirements-notebook.txt
```
Buka [`LP_LastFM_Graph_Mining.ipynb`](LP_LastFM_Graph_Mining.ipynb) menggunakan Jupyter / VS Code dan jalankan seluruh sel (*Run All*).
