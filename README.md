# Dashboard Prediksi Kelulusan Mahasiswa — Institut Buatan Safwa

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://institut-buatan-safwa.streamlit.app/)

## 🔗 Tautan Penting
* **Live Demo (Streamlit):** [https://institut-buatan-safwa.streamlit.app/](https://institut-buatan-safwa.streamlit.app/)
* **Repositori GitHub:** [https://github.com/sadhyasora-bit/UAP-002-ML](https://github.com/sadhyasora-bit/UAP-002-ML)
* **Dataset Asli (Kaggle):** [Students Academic Performance](https://www.kaggle.com/datasets/sharmajicoder/students-academic-performance)
* **Data Proses (Google Drive):** [Folder Data & Artefak Proses](https://drive.google.com/drive/folders/17jsQoMqCp2ji3K4fuF7oY1hRdj6TbJDx?usp=drive_link)

---

## 1. Deskripsi Proyek (*Project Description*)

### Latar Belakang
Banyak institusi pendidikan mengalami kesulitan dalam mendeteksi mahasiswa yang berisiko gagal lulus lebih awal karena faktor yang memengaruhi kelulusan tidak hanya berasal dari nilai akademik, tetapi juga dari kondisi non-akademik seperti tekanan finansial, keterlibatan orang tua, dan literasi digital. Tanpa sistem peringatan dini (*Early Warning System*), intervensi akademik sering kali terlambat diberikan.

### Tujuan
Proyek ini bertujuan untuk membangun aplikasi web berbasis *Machine Learning* dan *Deep Learning* yang mampu:
1. Memprediksi peluang kelulusan mahasiswa secara **individu** maupun **massal (*batch* CSV)**.
2. Membandingkan performa **3 model berbeda** (**FNN/MLP**, **Random Forest**, dan **XGBoost**) pada data tabular berskala besar.
3. Menyajikan penjelasan transparan atas setiap prediksi menggunakan pendekatan **Explainable AI (SHAP)** baik secara lokal (per mahasiswa) maupun global (seluruh data).
4. Memberikan rekomendasi tindak lanjut yang dapat ditindaklanjuti oleh dosen wali akademik.

---

## 2. Dataset (*Dataset Collection*)

Proyek ini menggunakan dataset tabular **`student_performance_75k.csv`** yang memenuhi kriteria modul (minimal 50.000 data dan 12 kolom):
* **Jumlah Data:** 75.000 baris (*stratified split* 80:20 — 60.000 data latih, 15.000 data uji)
* **Jumlah Fitur:** 13 fitur input (akademik & non-akademik)
* **Sumber Dataset Asli:** [Kaggle — Students Academic Performance](https://www.kaggle.com/datasets/sharmajicoder/students-academic-performance)
* **Arsip Data Proses:** [Google Drive](https://drive.google.com/drive/folders/17jsQoMqCp2ji3K4fuF7oY1hRdj6TbJDx?usp=drive_link)

### Daftar Fitur
| Kategori | Fitur | Keterangan |
| :--- | :--- | :--- |
| **Akademik & Evaluasi** | `computer_score`, `math_score`, `science_score`, `english_score`, `history_score` | Nilai mata kuliah (skala 0–100) |
| | `previous_gpa` | IPK semester sebelumnya (skala 0.00–4.00) |
| | `quiz_avg` | Rata-rata nilai kuis (skala 0–100) |
| | `project_score` | Nilai proyek (skala 0–100) |
| **Aktivitas & Non-Akademik** | `coding_practice_hours` | Jam latihan coding per minggu |
| | `tuition_hours` | Jam bimbingan / les tambahan |
| | `digital_literacy` | Tingkat literasi digital (skala 1.5–9.0) |
| | `financial_stress` | Tingkat tekanan finansial (skala 1.5–9.0) |
| | `parent_involvement` | Keterlibatan orang tua / wali (skala 1.5–9.0) |

---

## 3. Struktur Direktori

```text
UAP-002-ML/
├── app.py                        # Kode utama aplikasi Streamlit
├── requirements.txt              # Daftar dependensi Python
├── README.md                     # Dokumentasi proyek
├── data/
│   └── student_performance_75k.csv
├── models/
│   ├── fnn_model.joblib          # Model Feedforward Neural Network (MLP)
│   ├── rf_model.joblib           # Model Random Forest
│   ├── xgb_model.json            # Model XGBoost
│   ├── scaler.joblib             # StandardScaler untuk preprocessing
│   ├── feature_cols.joblib       # Urutan kolom fitur
│   ├── model_comparison.csv      # Tabel hasil evaluasi 3 model
│   ├── confusion_matrices.png    # Visualisasi Confusion Matrix
│   └── shap_summary.png          # Visualisasi Global SHAP Summary Plot
└── assets/
    ├── latar-biru.jpg
    ├── latar ibs.avif
    ├── dosen ibs.jpg
    └── logo IBS.png
