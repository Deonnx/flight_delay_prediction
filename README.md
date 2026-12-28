# ✈️ Flight Delay Prediction Using XGBoost and Random Forest

Aplikasi web berbasis **Streamlit** untuk memprediksi risiko keterlambatan penerbangan (*flight delay*) berdasarkan jadwal pra-keberangkatan menggunakan perbandingan dua algoritma *ensemble learning*: **Random Forest (Bagging)** dan **XGBoost (Boosting)**.

---

## 🌐 Live Demo

- **Streamlit Community Cloud:** *(tempel URL `https://<nama-app>.streamlit.app` di sini setelah deploy selesai)*
- **Repositori GitHub:** https://github.com/Deonnx

---

## 📌 Latar Belakang & Deskripsi Proyek

Keterlambatan penerbangan berdampak langsung pada biaya operasional maskapai, koneksi jadwal penumpang, dan efisiensi bandara. Proyek ini memanfaatkan pendekatan *supervised binary classification* pada data historis jadwal penerbangan Amerika Serikat tahun 2024 untuk memperkirakan apakah suatu penerbangan akan tiba **tepat waktu** atau **terlambat** hanya dari informasi yang sudah tersedia **sebelum pesawat lepas landas**.

- **Kategori:** Transportation
- **Tipe Data:** Tabular
- **Target Klasifikasi (`target`):**
  - `0` — **On-Time** (`arr_delay < 15 menit`)
  - `1` — **Delayed** (`arr_delay >= 15 menit`)

---

## 📊 Sumber Dataset

- **Dataset:** [Flight Data 2024 (Kaggle — `hrishitpatil/flight-data-2024`)](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024)
- **Strategi Sampling:** File utama `flight_data_2024.csv` berukuran jutaan baris sehingga diambil **50.000 baris bersih** secara merata lintas bulan (Januari–Desember 2024) menggunakan *chunked sampling* di Google Colab (`cancelled == 0`, `diverted == 0`, bebas *missing value*). Pendekatan ini memenuhi kriteria minimal **20.000 baris** sekaligus menjaga proses *training* tetap ringan. *(File `flight_data_2024_sample.csv` bawaan Kaggle tidak dipakai karena hanya berisi 10.000 baris.)*

### Fitur yang Digunakan (15 Fitur Pra-Keberangkatan)

- **12 Fitur Mentah:** `month`, `day_of_month`, `day_of_week`, `op_unique_carrier`, `origin`, `origin_state_nm`, `dest`, `dest_state_nm`, `crs_dep_time`, `crs_arr_time`, `crs_elapsed_time`, `distance`
- **3 Fitur Hasil *Feature Engineering*:** `dep_hour`, `arr_hour`, `is_weekend`

### Pencegahan *Data Leakage*

Kolom yang baru diketahui saat atau setelah pesawat berangkat/mendarat sengaja **dibuang** agar evaluasi model tetap realistis:

```text
dep_time, dep_delay, taxi_out, wheels_off, wheels_on, taxi_in,
arr_time, arr_delay, cancelled, cancellation_code, diverted,
actual_elapsed_time, air_time, carrier_delay, weather_delay,
nas_delay, security_delay, late_aircraft_delay
```

---

## ⚙️ Alur Preprocessing & Modeling

1. **Train-Test Split (80:20, `stratify=y`):** Pembagian data dilakukan terlebih dahulu sebelum *encoding*, *scaling*, maupun *resampling* agar tidak terjadi kebocoran informasi ke data uji.
2. **Preprocessing (`ColumnTransformer`):**
   - Numerik: `StandardScaler`
   - Kategorikal kardinalitas rendah (`op_unique_carrier`): `OneHotEncoder(handle_unknown="ignore")`
   - Kategorikal kardinalitas tinggi (`origin`, `origin_state_nm`, `dest`, `dest_state_nm`): `OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=45)` untuk menjaga efisiensi memori dan ukuran artefak.
3. **Class Balancing (`SMOTE`):** Diterapkan **hanya pada data *training*** apabila rasio kelas minoritas `< 40%`. Data *testing* dibiarkan asli agar metrik evaluasi mencerminkan kondisi sebenarnya.
4. **Serialisasi Artefak:** Objek *preprocessor* disimpan via `joblib` (`models/preprocessor.pkl`), Random Forest via `joblib` terkompresi (`models/model_rf.pkl`), dan XGBoost dalam format native JSON (`models/model_xgb.json`).

---

## 🤖 Perbandingan Model

| Aspek | Random Forest (`RandomForestClassifier`) | XGBoost (`XGBClassifier`) |
| :--- | :--- | :--- |
| **Pendekatan** | **Bagging** — banyak pohon dibangun paralel dan independen | **Boosting** — pohon dibangun berurutan untuk mengoreksi error pohon sebelumnya |
| **Karakteristik** | Stabil terhadap *noise* dan variasi data | Umumnya tajam dan efisien pada data tabular kompleks |
| **Konfigurasi Utama** | `n_estimators=150`, `max_depth=14`, `min_samples_leaf=5` | `n_estimators=250`, `max_depth=6`, `learning_rate=0.07`, `subsample=0.8`, `colsample_bytree=0.8` |
| **Format Model** | `models/model_rf.pkl` (`joblib`, `compress=3`) | `models/model_xgb.json` (format native XGBoost) |

### Hasil Evaluasi (Test Set Asli — Tanpa SMOTE)

> Salin angka persis dari file `models/metadata.json` atau tab **Evaluasi & Perbandingan** di aplikasi Streamlit.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Bagging)** | — | — | — | — | — |
| **XGBoost (Boosting)** | — | — | — | — | — |

**Catatan Pemilihan Metrik:** Pada kasus keterlambatan penerbangan yang cenderung tidak seimbang (*imbalanced*), **F1-Score** dan **ROC-AUC** menjadi tolok ukur utama di samping *Accuracy*, karena model yang selalu menebak `On-Time` bisa menghasilkan akurasi tinggi namun memiliki *Recall* buruk terhadap penerbangan yang terlambat.

Grafik *Confusion Matrix*, perbandingan metrik, serta *Top 12 Feature Importance* dapat dilihat langsung di file `flight_delay_training.ipynb` maupun pada tab **Evaluasi & Perbandingan** di web app.

---

## 🗂️ Struktur Repositori

```text
.
├── .streamlit/
│   └── config.toml                 # Konfigurasi tema dark mode & aksen oranye
├── models/
│   ├── metadata.json               # Metrik evaluasi, daftar bandara/maskapai, & versi library
│   ├── model_rf.pkl                # Model Random Forest terlatih
│   ├── model_xgb.json              # Model XGBoost terlatih (native JSON)
│   └── preprocessor.pkl            # ColumnTransformer (Scaler + OneHotEncoder)
├── app.py                          # Aplikasi web interaktif Streamlit
├── flight_delay_training.ipynb     # Notebook training, EDA, evaluasi, & ekspor artefak (Colab)
├── requirements.txt                # Daftar dependensi deployment (Python 3.12)
└── README.md                       # Dokumentasi proyek
```

---

## 🛠️ Tech Stack

- **Bahasa & Runtime:** Python 3.12 (default Streamlit Community Cloud)
- **Web Framework:** Streamlit `1.69.0`
- **Machine Learning:** Scikit-Learn `1.10.0`, XGBoost `3.5.0`, Joblib `1.6.0`
- **Data & Visualisasi:** Pandas, NumPy, Plotly `7.3.0`
- **Training Only (Colab):** `imbalanced-learn` (`0.14.2`), `kagglehub`, `matplotlib` *(tidak dipasang di `requirements.txt` server)*

---

## 🚀 Instalasi & Cara Menjalankan Secara Lokal

### Opsi 1 — Menggunakan `pip` & `venv`

```bash
git clone [https://github.com/Deonnx/](https://github.com/Deonnx/)<nama-repo>.git
cd <nama-repo>

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

### Opsi 2 — Menggunakan PDM

```bash
git clone [https://github.com/Deonnx/](https://github.com/Deonnx/)<nama-repo>.git
cd <nama-repo>

pdm init
pdm add -r requirements.txt
pdm run streamlit run app.py
```

Setelah perintah dijalankan, buka alamat lokal **`http://localhost:8501`** di browser.

---

## 🖥️ Fitur Aplikasi Web

1. **Prediksi Delay:** Form input jadwal penerbangan (maskapai, bandara asal/tujuan dengan deteksi *state* otomatis, bulan/tanggal/hari, jam berangkat & tiba terjadwal, estimasi durasi, jarak) yang menampilkan prediksi **Random Forest vs XGBoost secara berdampingan** lengkap dengan probabilitas delay.
2. **Evaluasi & Perbandingan:** Tabel metrik kedua model, grafik perbandingan (*Accuracy*, *Precision*, *Recall*, *F1-Score*, *ROC-AUC*), *Confusion Matrix*, dan *Top 12 Feature Importance*.
3. **Dataset & Anti-Leakage:** Rangkuman distribusi kelas sebelum dan sesudah SMOTE, daftar 15 fitur pra-keberangkatan, daftar kolom *leakage* yang dibuang, serta versi library saat *training*.

---

## 👤 Penulis

- **Nama:** Octa Nandika Ardhiansyah
- **NIM:** 202510370110197
- **Program Studi:** Teknik Informatika — Universitas Muhammadiyah Malang (UMM)
- **GitHub:** [@Deonnx](https://github.com/Deonnx)