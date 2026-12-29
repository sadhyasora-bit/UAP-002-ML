# Dashboard Prediksi Kelulusan Mahasiswa — Institut Buatan Safwa

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://institut-buatan-safwa.streamlit.app/)

---

## 1. Project Description

### Background

Institusi pendidikan sering kesulitan mendeteksi mahasiswa yang berisiko gagal lulus lebih awal karena faktor penentu kelulusan tidak hanya berasal dari nilai akademik, tetapi juga kondisi non-akademik seperti tekanan finansial, keterlibatan orang tua, dan literasi digital.

### Objectives

Aplikasi web ini dikembangkan untuk:

1. Memprediksi peluang kelulusan mahasiswa secara **individu** maupun **massal (*batch* CSV)**.
2. Membandingkan performa **3 model** (**FNN/MLP**, **Random Forest**, dan **XGBoost**) pada dataset tabular `student_performance_75k.csv` (**75.000 baris**, **13 fitur**, *stratified split* 80:20).
3. Memberikan penjelasan prediksi secara transparan menggunakan **Explainable AI (SHAP)** baik lokal maupun global, lengkap dengan rekomendasi tindak lanjut akademik.

**Dataset Source (Kaggle):** [Students Academic Performance](https://www.kaggle.com/datasets/sharmajicoder/students-academic-performance)

**Processed Data (Google Drive):** [Folder Data & Artefak Proses](https://drive.google.com/drive/folders/17jsQoMqCp2ji3K4fuF7oY1hRdj6TbJDx?usp=drive_link)

**GitHub Repository:** [UAP-002-ML](https://github.com/sadhyasora-bit/UAP-002-ML)

---

## 2. Installation Steps

1. **Clone repositori:**

   ```bash
   git clone https://github.com/sadhyasora-bit/UAP-002-ML.git
   cd UAP-002-ML
   ```

2. **Buat dan aktifkan virtual environment (opsional):**

   ```bash
   python -m venv venv

   # Windows:
   venv\Scripts\activate

   # Linux/Mac:
   source venv/bin/activate
   ```

3. **Instal dependensi:**

   ```bash
   pip install -r requirements.txt
   ```

   *Disarankan menggunakan Python 3.11 atau 3.12 dengan `scikit-learn==1.6.1` agar kompatibel dengan file `.joblib`.*

4. **Jalankan aplikasi web:**

   ```bash
   streamlit run app.py
   ```

Aplikasi akan berjalan secara lokal di `http://localhost:8501`.

---

## 3. Model Description

Tiga model digunakan untuk klasifikasi biner (**Proyeksi Lulus** vs **Perlu Bantuan**):

- **Feedforward Neural Network (FNN / MLP):** Berbasis `MLPClassifier` dengan *input scaling* (`StandardScaler`). Menjadi model terbaik untuk akurasi umum karena mampu menangkap pola non-linear antar fitur.
- **XGBoost (`XGBClassifier`):** Algoritma *gradient boosting* berbasis pohon keputusan (disimpan sebagai `xgb_model.json`). Paling efektif sebagai *Early Warning System* karena sensitivitas (*Recall*) tertinggi pada kelas **Perlu Bantuan**.
- **Random Forest (`RandomForestClassifier`):** Algoritma *ensemble bagging* yang stabil dan tahan terhadap *overfitting*, digunakan sebagai model pembanding dengan keseimbangan *Precision–Recall* yang baik.

### Model Evaluation Approach

Evaluasi model dilakukan menggunakan data pengujian yang dipisahkan melalui metode *stratified train-test split* dengan proporsi:

- Training data: 80% (60.000 data).
- Testing data: 20% (15.000 data).

Pendekatan stratifikasi digunakan untuk mempertahankan distribusi kelas pada data pelatihan dan pengujian.

---

## 4. Results and Analysis

Pengujian dilakukan pada **15.000 data uji** (*stratified split* 80:20 dari 75.000 data):

- **FNN (MLP):** Akurasi umum tertinggi (**89,75%**, F1-Macro **82,76%**).
- **XGBoost:** Paling sensitif sebagai *Early Warning System* dengan **Recall kelas Perlu Bantuan tertinggi (85%)**.
- **Random Forest:** Keseimbangan *Precision–Recall* yang stabil sebagai pembanding.

*Detail seluruh metrik evaluasi tersedia di `models/model_comparison.csv`.*

### 4.1 Confusion Matrix

Confusion Matrix digunakan untuk mengevaluasi kemampuan masing-masing model dalam mengklasifikasikan data aktual dan membandingkannya dengan hasil prediksi.

Visualisasi berikut memperlihatkan perbandingan hasil klasifikasi dari ketiga model, yaitu Random Forest, XGBoost, dan FNN (MLP).

![Confusion Matrix Comparison - Random Forest, XGBoost, and FNN](models/confusion_matrices.png)

Berdasarkan visualisasi Confusion Matrix, evaluasi dilakukan dengan memperhatikan empat komponen utama:

- **True Negative (TN):** Data kelas negatif yang berhasil diprediksi dengan benar.
- **False Positive (FP):** Data kelas negatif yang salah diprediksi sebagai kelas positif.
- **False Negative (FN):** Data kelas positif yang salah diprediksi sebagai kelas negatif.
- **True Positive (TP):** Data kelas positif yang berhasil diprediksi dengan benar.

Ketiga model menunjukkan karakteristik performa yang berbeda. FNN memiliki akurasi keseluruhan tertinggi, sedangkan XGBoost memberikan perhatian khusus pada kemampuan mendeteksi mahasiswa yang termasuk dalam kelas Perlu Bantuan.

### 4.2 Global Feature Importance (SHAP — XGBoost)

Untuk memahami faktor-faktor yang memengaruhi hasil prediksi, penelitian ini menggunakan **SHAP (SHapley Additive exPlanations)** sebagai pendekatan Explainable AI.

SHAP Summary Plot berikut menunjukkan distribusi kontribusi setiap fitur terhadap output model XGBoost.

![SHAP Summary Plot - XGBoost](models/shap_summary.png)

Interpretasi visualisasi:

- **Feature Importance:** Urutan fitur dari atas ke bawah menunjukkan tingkat kepentingan relatif berdasarkan rata-rata absolut nilai SHAP.
- **SHAP Value:** Menunjukkan arah dan besarnya kontribusi fitur terhadap output prediksi model.
- **Feature Value:** Warna biru menunjukkan nilai fitur rendah, sedangkan warna merah menunjukkan nilai fitur tinggi.
- **Positive SHAP Value:** Menunjukkan kontribusi fitur yang meningkatkan output model.
- **Negative SHAP Value:** Menunjukkan kontribusi fitur yang menurunkan output model.

**5 Faktor Paling Berpengaruh:**

`computer_score`, `math_score`, `science_score`, `previous_gpa`, dan `english_score` menjadi indikator utama kelulusan.

**Faktor Penurun Peluang:**

`financial_stress` adalah faktor yang menurunkan peluang lulus ketika nilainya tinggi.

Analisis SHAP membantu memberikan transparansi terhadap proses pengambilan keputusan model sehingga hasil prediksi tidak hanya berupa klasifikasi, tetapi juga dapat dianalisis berdasarkan kontribusi masing-masing fitur.

---

## 5. Model Artifacts

Seluruh model hasil pelatihan dan artefak pendukung disimpan dalam direktori `models/`.

| File | Description |
|---|---|
| `fnn_model.joblib` | Model Feedforward Neural Network (MLP) |
| `rf_model.joblib` | Model Random Forest |
| `xgb_model.joblib` | Model XGBoost dalam format Joblib |
| `xgb_model.json` | Model XGBoost dalam format JSON |
| `scaler.joblib` | StandardScaler untuk preprocessing fitur |
| `feature_cols.joblib` | Daftar fitur yang digunakan model |
| `model_comparison.csv` | Hasil perbandingan metrik evaluasi ketiga model |
| `confusion_matrices.png` | Visualisasi Confusion Matrix ketiga model |
| `shap_summary.png` | Visualisasi SHAP Summary Plot |

---

## 6. Live Demo Link

Aplikasi web yang telah di-*deploy* di Streamlit Community Cloud dapat diakses melalui:

**[https://institut-buatan-safwa.streamlit.app/](https://institut-buatan-safwa.streamlit.app/)**

---

## 7. Technologies Used

Teknologi dan library utama yang digunakan dalam pengembangan proyek ini:

- **Python:** Bahasa pemrograman utama.
- **Streamlit:** Pengembangan aplikasi web interaktif dan dashboard.
- **Pandas & NumPy:** Pengolahan dan manipulasi data.
- **Scikit-learn:** Preprocessing, klasifikasi, dan evaluasi model.
- **XGBoost:** Algoritma gradient boosting.
- **SHAP:** Explainable AI untuk interpretasi prediksi model.
- **Matplotlib:** Visualisasi hasil analisis dan evaluasi model.
- **Joblib:** Penyimpanan dan pemuatan model hasil pelatihan.

---

*Developed by Safwa Nusaibah — Machine Learning Project*
