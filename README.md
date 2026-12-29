Ini versi **`README.md`** yang sudah disusun **persis mengikuti urutan 5 poin wajib** pada modul **UAP - ML**:

```markdown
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

* **Dataset Source (Kaggle):** [Students Academic Performance](https://www.kaggle.com/datasets/sharmajicoder/students-academic-performance)
* **Processed Data (Google Drive):** [Folder Data & Artefak Proses](https://drive.google.com/drive/folders/17jsQoMqCp2ji3K4fuF7oY1hRdj6TbJDx?usp=drive_link)
* **GitHub Repository:** [https://github.com/sadhyasora-bit/UAP-002-ML](https://github.com/sadhyasora-bit/UAP-002-ML)

---

## 2. Installation Steps
1. **Clone repositori:**
   ```bash
   git clone [https://github.com/sadhyasora-bit/UAP-002-ML.git](https://github.com/sadhyasora-bit/UAP-002-ML.git)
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


*(Disarankan menggunakan Python 3.11 atau 3.12 dengan `scikit-learn==1.6.1` agar kompatibel dengan file `.joblib`.)*
4. **Jalankan aplikasi web:**
```bash
streamlit run app.py

```


Aplikasi akan berjalan secara lokal di `http://localhost:8501`.

---

## 3. Model Description

Tiga model digunakan untuk klasifikasi biner (**Proyeksi Lulus** vs **Perlu Bantuan**):

* **Feedforward Neural Network (FNN / MLP):** Berbasis `MLPClassifier` dengan *input scaling* (`StandardScaler`). Menjadi model terbaik untuk akurasi umum karena mampu menangkap pola non-linear antar fitur.
* **XGBoost (`XGBClassifier`):** Algoritma *gradient boosting* berbasis pohon keputusan (disimpan sebagai `xgb_model.json`). Paling efektif sebagai *Early Warning System* karena sensitivitas (*Recall*) tertinggi pada kelas **Perlu Bantuan**.
* **Random Forest (`RandomForestClassifier`):** Algoritma *ensemble bagging* yang stabil dan tahan terhadap *overfitting*, digunakan sebagai model pembanding dengan keseimbangan *Precision–Recall* yang baik.

---

## 4. Results and Analysis

Pengujian dilakukan pada **15.000 data uji** (*stratified split* 80:20 dari 75.000 data):

* **FNN (MLP):** Akurasi umum tertinggi (**89,75%**, F1-Macro **82,76%**).
* **XGBoost:** Paling sensitif sebagai *Early Warning System* dengan **Recall kelas Perlu Bantuan tertinggi (85%)**.
* **Random Forest:** Keseimbangan *Precision–Recall* yang stabil sebagai pembanding.

*(Detail seluruh metrik evaluasi tersedia di `models/model_comparison.csv`.)*

### Confusion Matrix

### Global Feature Importance (SHAP — XGBoost)

* **5 Faktor Paling Berpengaruh:** `computer_score`, `math_score`, `science_score`, `previous_gpa`, dan `english_score` menjadi indikator utama kelulusan.
* **Faktor Penurun Peluang:** `financial_stress` adalah faktor yang menurunkan peluang lulus ketika nilainya tinggi.

---

## 5. Live Demo Link

Aplikasi web yang telah di-*deploy* di Streamlit Community Cloud dapat diakses melalui:

👉 **[https://institut-buatan-safwa.streamlit.app/](https://institut-buatan-safwa.streamlit.app/)**

```

```
