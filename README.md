# ✈️ Flight Delay Prediction
### Machine Learning-Based Flight Delay Classification Using XGBoost and Random Forest

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://flightdelaypredicti0n.streamlit.app/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-FF6600)](https://xgboost.readthedocs.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Flight%20Data%202024-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024)

<div align="center">
  <img src="https://img.shields.io/badge/Best%20F1--Score-38.51%25-brightgreen" alt="Best F1-Score">
  <img src="https://img.shields.io/badge/Best%20ROC--AUC-0.6779-0EA5E9" alt="Best ROC-AUC">
  <img src="https://img.shields.io/badge/Best%20Accuracy-78.80%25-blue" alt="Best Accuracy">
  <img src="https://img.shields.io/badge/Models-2-purple" alt="Two ensemble models">
  <img src="https://img.shields.io/badge/Sampled%20Data-50%2C000%20Rows-FF6600" alt="50,000 sampled rows">
</div>

<div align="center">
  <h3>Anticipate delays before takeoff.</h3>
  <p>Predict · Compare · Understand</p>
</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Data Preprocessing](#-data-preprocessing)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Error Analysis & Limitations](#-error-analysis--limitations)
- [Comprehensive Model Comparison](#-comprehensive-model-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Contributors](#-contributors)
- [Acknowledgments](#-acknowledgments)
- [Contact](#-contact)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

**Flight Delay Prediction** is an interactive web application built with **Streamlit** to estimate whether a scheduled commercial flight will arrive on time or be delayed using **pre-departure information only**. It directly compares two tree-based ensemble paradigms on tabular aviation data: **Random Forest (Bagging)** and **XGBoost (Gradient Boosting)**.

Flight delays affect airline operating costs, passenger connections, and airport throughput. Beyond predicting delay risk side by side, this project demonstrates disciplined tabular ML engineering—explicitly preventing **data leakage** by excluding post-departure columns, applying **SMOTE** exclusively to the training partition, and evaluating both models on an untouched held-out test set.

### 🎓 Academic Context

- **Developer:** Octa Nandika Ardhiansyah
- **Student ID (NIM):** 202510370110197
- **Course:** Machine Learning
- **Institution:** Universitas Muhammadiyah Malang (UMM)
- **Class:** Informatics — International Class (Class A)
- **Theme:** Transportation
- **Data Type:** Tabular

### 🌟 Project Highlights

- Side-by-side comparison of **Random Forest (Bagging)** and **XGBoost (Gradient Boosting)** on identical splits.
- **50,000 clean rows** sampled across all 12 months of 2024 from the Kaggle BTS-derived dataset (`flight_data_2024.csv`).
- Strict **anti-leakage feature design**: 15 pre-departure features retained (`205` encoded columns after One-Hot Encoding), 18 post-departure/filter columns dropped.
- Leakage-free preprocessing (`ColumnTransformer` + train-only `SMOTE` expanding minority training samples from `8,566` to `31,434`).
- Dark-mode Streamlit dashboard with orange accents for real-time prediction, model analytics, and dataset transparency.
- Model training and artifact export conducted in **Google Colab** (`flight_delay_training.ipynb`).

> This application is an academic prototype for pre-departure flight delay classification based on historical 2024 U.S. schedule records. It does not incorporate real-time weather, air-traffic control disruptions, or aircraft turnaround feeds and should not be used for operational airline dispatch.

---

## 📊 Dataset

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset | Flight Delay Dataset — 2024 |
| Source | [Kaggle — `hrishitpatil/flight-data-2024`](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024) |
| Underlying Origin | U.S. Bureau of Transportation Statistics (BTS TranStats) |
| Full Source File | `flight_data_2024.csv` (millions of rows, 35 columns) |
| Sampled Clean Dataset | **50,000 rows** (chunked across Jan–Dec 2024; `cancelled == 0`, `diverted == 0`) |
| Target Classes | **2** (`0` = On-Time, `1` = Delayed ≥ 15 min) |
| Raw + Engineered Features | **15** pre-departure features (12 raw + 3 engineered) |
| Encoded Feature Dimension | **205 columns** after `OneHotEncoder` + `StandardScaler` |
| Split Strategy | Stratified 80 / 20 (`random_state = 42`) |

> The bundled `flight_data_2024_sample.csv` file on Kaggle (10,000 rows) is **not** used because it falls below the project's 20,000-row minimum threshold. Instead, 50,000 clean rows are drawn evenly across the full 2024 file via chunked reading in Colab.

### Class Distribution

| Split | On-Time (`0`) | Delayed (`1`) | Total |
|---|---:|---:|---:|
| Training (before SMOTE) | 31,434 (78.59%) | 8,566 (21.42%) | 40,000 |
| Training (after SMOTE) | 31,434 (50.00%) | 31,434 (50.00%) | 62,868 |
| Held-out Testing (untouched) | 7,859 (78.59%) | 2,141 (21.41%) | 10,000 |
| **Total Sampled (Original)** | **39,293 (78.59%)** | **10,707 (21.41%)** | **50,000** |

### 📈 Data Distribution Visualization

```text
Original Split (50,000 rows)
  Training (raw)   80%  ████████████████████████████████  40,000
  Testing          20%  ████████                          10,000

Target Balance (50,000 rows)
  On-Time (0)    78.6%  ███████████████████████████████   39,293
  Delayed (1)    21.4%  █████████                         10,707

Training Set After SMOTE (62,868 rows)
  On-Time (0)    50.0%  ████████████████████              31,434
  Delayed (1)    50.0%  ████████████████████              31,434
```

### ⚖️ Feature Selection & Anti-Leakage Strategy

To prevent the models from relying on values unavailable before takeoff, columns are separated strictly by schedule-time availability:

- **12 Raw Pre-Departure Features:** `month`, `day_of_month`, `day_of_week`, `op_unique_carrier`, `origin`, `origin_state_nm`, `dest`, `dest_state_nm`, `crs_dep_time`, `crs_arr_time`, `crs_elapsed_time`, `distance`
- **3 Engineered Features:** `dep_hour`, `arr_hour`, `is_weekend`
- **18 Excluded Leakage / Filter Columns:**

```text
dep_time, dep_delay, taxi_out, wheels_off, wheels_on, taxi_in,
arr_time, arr_delay, cancelled, cancellation_code, diverted,
actual_elapsed_time, air_time, carrier_delay, weather_delay,
nas_delay, security_delay, late_aircraft_delay
```

`cancelled` and `diverted` are used only to filter for completed flights (`== 0`), while `arr_delay` is used solely to derive the binary target (`arr_delay >= 15`) and dropped immediately afterward.

---

## ⚙️ Data Preprocessing

Both models share the exact same stratified split and fitted `ColumnTransformer` to ensure a fair, reproducible comparison.

```text
Kaggle Flight Delay Dataset — 2024
    ↓
Chunked Balanced Sampling Across Months (50,000 clean rows)
    ↓
Feature Engineering (dep_hour, arr_hour, is_weekend) & Leakage Column Removal
    ↓
Stratified Train-Test Split (80% Train = 40,000 / 20% Test = 10,000)
    ↓
ColumnTransformer Fit on Train Only → 205 Encoded Features
    ↓
Train-Only SMOTE (active: True | {'0': 31434, '1': 8566} → {'0': 31434, '1': 31434})
    ↓
Model Training (Random Forest & XGBoost) → Untouched Test Evaluation (10,000 rows)
```

### Preprocessing Configuration

| Feature Group | Columns | Transformer |
|---|---|---|
| Numerical (10) | `month`, `day_of_month`, `day_of_week`, `crs_dep_time`, `crs_arr_time`, `crs_elapsed_time`, `distance`, `dep_hour`, `arr_hour`, `is_weekend` | `StandardScaler()` |
| Categorical — Low Cardinality (1) | `op_unique_carrier` | `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` |
| Categorical — High Cardinality (4) | `origin`, `origin_state_nm`, `dest`, `dest_state_nm` | `OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=45, sparse_output=False)` |
| Class Balancing | Training split only | `SMOTE(random_state=42)` (minority class ratio was `21.42%` < `40%`) |

After transformation, the 15 input features expand to **205 columns**. The fitted preprocessor is serialized to [`models/preprocessor.pkl`](models/preprocessor.pkl) via `joblib`, ensuring identical feature transformations during Streamlit inference.

---

## 🏗️ Models Architecture

### 1️⃣ Random Forest (`RandomForestClassifier` — Bagging)

Random Forest serves as the bagging ensemble baseline, constructing independent decision trees on bootstrapped training samples with random feature subsets and aggregating predictions by probability averaging.

**Pipeline Overview:**

```text
Preprocessed Matrix (62,868 × 205 after SMOTE)
    ↓
Bootstrap Sampling + Random Feature Subsets (150 Trees in Parallel)
    ↓
Decision Trees (max_depth=14, min_samples_leaf=5)
    ↓
Soft Probability Averaging across Ensemble
    ↓
Binary Prediction (0 = On-Time, 1 = Delayed)
```

**Training Configuration:**
- `n_estimators = 150`
- `max_depth = 14`
- `min_samples_leaf = 5`
- `random_state = 42`, `n_jobs = -1`
- Saved Artifact: [`models/model_rf.pkl`](models/model_rf.pkl) (`joblib`, `compress=3`)

---

### 2️⃣ XGBoost (`XGBClassifier` — Gradient Boosting)

XGBoost builds shallow decision trees sequentially, where each new tree optimizes residual log-loss errors left by the preceding ensemble with regularization and subsampling.

**Pipeline Overview:**

```text
Preprocessed Matrix (62,868 × 205 after SMOTE)
    ↓
Sequential Boosted Trees (250 Rounds, learning_rate=0.07)
    ↓
Regularized Splits (max_depth=6, subsample=0.8, colsample_bytree=0.8)
    ↓
Log-Loss Optimization (eval_metric="logloss")
    ↓
Sigmoid Probability → Binary Prediction (0 = On-Time, 1 = Delayed)
```

**Training Configuration:**
- `n_estimators = 250`
- `max_depth = 6`
- `learning_rate = 0.07`
- `subsample = 0.8`, `colsample_bytree = 0.8`
- `eval_metric = "logloss"`, `random_state = 42`, `n_jobs = -1`
- Saved Artifact: [`models/model_xgb.json`](models/model_xgb.json) (native XGBoost JSON)

**Training Notebook:** [`flight_delay_training.ipynb`](flight_delay_training.ipynb)

---

## 📊 Performance Comparison

### 🏆 Overall Model Performance

Evaluated on the exact same untouched held-out test set of **10,000 flights** (`7,859` On-Time, `2,141` Delayed — no SMOTE applied) using the default `0.50` decision threshold:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Random Forest (Bagging)** | 70.78% | 35.04% | **42.74%** | **38.51%** | 0.6535 |
| **XGBoost (Boosting)** | **78.80%** | **53.42%** | 7.66% | 13.40% | **0.6779** |

### 📈 Performance Visualization

```text
Accuracy (Test Set Majority Baseline = 78.59%)
  XGBoost        ████████████████████████████████          78.80%
  Random Forest  ████████████████████████████              70.78%

F1-Score (Primary Imbalance-Aware Metric at Threshold = 0.50)
  Random Forest  ███████████████                           38.51%
  XGBoost        █████                                     13.40%

ROC-AUC (Threshold-Independent Ranking Quality)
  XGBoost        ███████████████████████████               0.6779
  Random Forest  ██████████████████████████                0.6535
```

### ⚡ Key Insight: Accuracy vs. Recall Trade-Off

Although **XGBoost** achieves a higher overall **Accuracy** (`78.80%`, `+8.02` percentage points over Random Forest) and stronger **ROC-AUC** (`0.6779`, `+0.0244`), that accuracy sits only slightly above the **78.59% majority-class baseline** (predicting `On-Time` for every flight). At the default `0.50` probability cutoff, XGBoost is highly conservative—flagging only **307 of 10,000 flights (3.07%)** as delayed—which yields better **Precision** (`53.42%`) but misses most actual delays (`Recall = 7.66%`, `F1-Score = 13.40%`).

Conversely, **Random Forest** flags **2,611 flights (26.11%)** as delayed, trading lower accuracy and precision for substantially stronger delay detection (`Recall = 42.74%`, `+35.08` percentage points) and **F1-Score (`38.51%`, `+25.11` percentage points)**.

Interactive Plotly charts comparing these metrics, Confusion Matrices, and **Top 12 Feature Importances** are available inside the **Evaluasi & Perbandingan** tab of the web app and in `flight_delay_training.ipynb`.

---

## 🔍 Error Analysis & Limitations

### Confusion Matrix Summary (10,000 Held-out Test Flights)

| Model | True Negative (On-Time ✓) | False Positive (False Alarm) | False Negative (Missed Delay) | True Positive (Delayed ✓) | Correct / Incorrect |
|---|---:|---:|---:|---:|---:|
| **Random Forest (Bagging)** | 6,163 | 1,696 | 1,226 | **915** | 7,078 / 2,922 |
| **XGBoost (Boosting)** | **7,716** | **143** | 1,977 | 164 | **7,880 / 2,120** |

### How to Interpret the Confusion Matrix

- **True Positive (Delayed ✓):** Actual delayed flight correctly flagged before takeoff (RF caught `915` delays vs. XGBoost's `164`).
- **False Negative (Missed Delay):** Actual delayed flight mistakenly predicted as on-time — costly for tight passenger connections (RF missed `1,226` vs. XGBoost's `1,977`).
- **False Positive (False Alarm):** Actual on-time flight flagged as delayed (RF triggered `1,696` false alarms vs. XGBoost's `143`).
- **True Negative (On-Time ✓):** Actual on-time flight correctly predicted as on-time (XGBoost got `7,716` right vs. RF's `6,163`).

### ⚠️ Evaluation Limitations

- **No Real-Time Operational Signals:** Pre-departure features intentionally exclude live weather radar, airport congestion, air-traffic control ground stops, and incoming aircraft late arrivals, creating a natural performance ceiling (reflected in ROC-AUC values of `0.6535`–`0.6779`).
- **Default `0.50` Classification Threshold:** XGBoost ranks delay probabilities better than Random Forest (`ROC-AUC = 0.6779` vs. `0.6535`), yet underperforms on Recall/F1 strictly because its `0.50` cutoff is too conservative on this test distribution. Tuning the decision threshold would unlock significantly higher Recall and F1-Score for XGBoost.
- **Sampled Snapshot:** Training uses 50,000 rows from the 2024 U.S. BTS dataset rather than the full multi-million-row archive; generalization to other years or non-U.S. carriers is not evaluated.
- **High-Cardinality Grouping:** Airports and states beyond the top 45 categories are grouped into an infrequent bucket by `OneHotEncoder(max_categories=45)`.
- **SMOTE Probability Shift:** Training on 50/50 SMOTE-resampled data shifts predicted probability priors relative to the real-world `21.41%` delay rate, so displayed probabilities should be interpreted as relative risk scores rather than strictly calibrated frequencies.

---

## 📊 Comprehensive Model Comparison

### Strengths & Weaknesses

| Model | Strengths | Weaknesses | Suggested Use |
|---|---|---|---|
| **Random Forest (Bagging)** | Best **F1-Score (38.51%)** and **Recall (42.74%)** at default cutoff; catches 915 of 2,141 delays | Higher false-alarm count (`1,696` FP); lower Accuracy (`70.78%`) and ROC-AUC (`0.6535`) | Default choice when catching potential delays matters more than false alarms |
| **XGBoost (Boosting)** | Highest **ROC-AUC (0.6779)**, **Accuracy (78.80%)**, and **Precision (53.42%)**; compact native JSON model | Very low **Recall (7.66%)** and **F1-Score (13.40%)** at default `0.50` threshold (`1,977` missed delays) | Best probability ranker and high-precision alert model (ideal candidate for threshold tuning) |

### 🏆 Model Selection

- **Side-by-side deployment:** Both models execute simultaneously on every query inside the Streamlit app so users can weigh Random Forest's higher sensitivity against XGBoost's conservative precision.
- **Best delay detector (`F1-Score` / `Recall` at `0.50`):** **Random Forest** (`F1 = 38.51%`, `Recall = 42.74%`).
- **Best ranking model (`ROC-AUC`):** **XGBoost** (`ROC-AUC = 0.6779`).

---

## 🎨 Key Features

The Streamlit application (`app.py`) uses a custom **dark-mode interface with orange accents** (`.streamlit/config.toml`) and is organized into three main tabs:

### 1. 🛫 Delay Prediction (`Prediksi Delay`)
- Interactive pre-departure flight form (airline, origin/destination airports with automatic state lookup, month/day/day-of-week, scheduled departure & arrival times, elapsed duration, and distance).
- Displays **Random Forest and XGBoost predictions side by side** with delay probability metrics and status indicators.

### 2. 📈 Evaluation & Comparison (`Evaluasi & Perbandingan`)
- Summary KPI cards (`50,000` clean rows, `15` pre-departure features, `F1-Score RF: 38.51%`, `F1-Score XGBoost: 13.40%`).
- Full held-out test-set comparison table (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`), interactive Plotly grouped bar chart, Confusion Matrices, and Top 12 Feature Importance visualizations.

### 3. 🗂️ Dataset & Anti-Leakage (`Dataset & Anti-Leakage`)
- Class distribution summary before and after train-only SMOTE resampling.
- Transparent listing of the 15 retained pre-departure features, the 18 excluded leakage columns, and the library versions logged in `models/metadata.json`.

---

## 🚀 Installation

### Prerequisites

- **Python 3.12** (matches Streamlit Community Cloud default runtime).
- **Git** and **pip** (or **PDM**).

### Step 1: Clone Repository

```bash
git clone [https://github.com/Deonnx/](https://github.com/Deonnx/)<nama-repo>.git
cd <nama-repo>
```

### Step 2: Create a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Verify Model Artifacts

Ensure the following files exist inside `models/` (raw CSV datasets are **not** required for inference):

```text
models/
├── metadata.json
├── model_rf.pkl
├── model_xgb.json
└── preprocessor.pkl
```

### Step 5: Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal (default: `http://localhost:8501`).

---

## 💻 Usage

### Using the Web Dashboard

1. Open the app and stay on the **Prediksi Delay** tab.
2. Select the airline carrier, origin airport, destination airport, flight date, scheduled departure/arrival times, elapsed time, and distance.
3. Click the predict button to compare **Random Forest** and **XGBoost** predictions and delay probabilities side by side.
4. Switch to **Evaluasi & Perbandingan** for test-set metrics, Confusion Matrices, and Feature Importances, or **Dataset & Anti-Leakage** to inspect preprocessing and leakage controls.

### Example Python Prediction

```python
import joblib
import pandas as pd
import xgboost as xgb

# Load saved preprocessing pipeline and models
preprocessor = joblib.load("models/preprocessor.pkl")
rf_model = joblib.load("models/model_rf.pkl")

xgb_model = xgb.XGBClassifier()
xgb_model.load_model("models/model_xgb.json")

# Sample pre-departure flight input (15 features)
sample = pd.DataFrame([{
    "month": 7,
    "day_of_month": 15,
    "day_of_week": 1,
    "op_unique_carrier": "DL",
    "origin": "ATL",
    "origin_state_nm": "Georgia",
    "dest": "LAX",
    "dest_state_nm": "California",
    "crs_dep_time": 1730,
    "crs_arr_time": 1930,
    "crs_elapsed_time": 300.0,
    "distance": 1947.0,
    "dep_hour": 17,
    "arr_hour": 19,
    "is_weekend": 0,
}])

X_proc = preprocessor.transform(sample)
rf_prob = rf_model.predict_proba(X_proc)[0, 1]
xgb_prob = xgb_model.predict_proba(X_proc)[0, 1]

print(f"Random Forest delay probability: {rf_prob:.2%}")
print(f"XGBoost delay probability:       {xgb_prob:.2%}")
```

### Reproducing the Training Pipeline (Google Colab)

1. Open [`flight_delay_training.ipynb`](flight_delay_training.ipynb) in Google Colab.
2. Download the dataset programmatically using `kagglehub`:

```python
import kagglehub

path = kagglehub.dataset_download("hrishitpatil/flight-data-2024")
print(path)
```

3. Run all cells sequentially to perform chunked sampling, EDA, preprocessing, train-only SMOTE balancing, model training, evaluation, and artifact export (`metadata.json`, `model_rf.pkl`, `model_xgb.json`, `preprocessor.pkl`).
4. Note that `imbalanced-learn`, `kagglehub`, and `matplotlib` are used only during training and excluded from deployment `requirements.txt` to keep cloud builds lightweight.

---

## 🌐 Live Demo

### 🚀 Try Flight Delay Prediction Online

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://flightdelaypredicti0n.streamlit.app/)

**Public demo:** [Flight Delay Prediction — Streamlit Community Cloud](https://flightdelaypredicti0n.streamlit.app/)

- Compare **Random Forest** and **XGBoost** delay probabilities in real time.
- Explore evaluation metrics, Confusion Matrices, and Top 12 Feature Importances via Plotly.
- Review anti-leakage controls and class distributions before/after SMOTE.

**Local demo:** `http://localhost:8501`

---

## 📁 Project Structure

```text
<nama-repo>/
│
├── .streamlit/
│   └── config.toml                 # Dark-mode & orange accent theme configuration
│
├── models/
│   ├── metadata.json               # Evaluation metrics, dropdown options, & library versions
│   ├── model_rf.pkl                # Trained Random Forest model (joblib, compressed)
│   ├── model_xgb.json              # Trained XGBoost model (native JSON)
│   └── preprocessor.pkl            # Fitted ColumnTransformer (Scaler + OneHotEncoder)
│
├── app.py                          # Main Streamlit web application
├── flight_delay_training.ipynb     # End-to-end training, EDA, evaluation, & export notebook
├── requirements.txt                # Deployment dependencies (Python 3.12)
└── README.md                       # Project documentation
```

*(Raw CSV datasets and `.venv/` are excluded from version control via `.gitignore`.)*

---

## 🛠️ Technologies Used

### Machine Learning & Balancing

![XGBoost](https://img.shields.io/badge/XGBoost-FF6600)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-00599C)
![Joblib](https://img.shields.io/badge/Joblib-Serialization-4B8BBE)

### Web Application & Visualization

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Colab%20EDA-11557C)

### Data Processing

![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![KaggleHub](https://img.shields.io/badge/KaggleHub-20BEFF?logo=kaggle&logoColor=white)

### Environment & Workflow

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Training-F9AB00?logo=googlecolab&logoColor=white)
![VS Code](https://img.shields.io/badge/VS%20Code-Editor-007ACC)
![GitHub](https://img.shields.io/badge/GitHub-Version%20Control-181717?logo=github&logoColor=white)

---

## 📈 Future Improvements

### 🔮 Planned Features

1. **Decision Threshold Tuning:** Add an interactive probability threshold slider (e.g., `0.20`–`0.80`) inside the Streamlit dashboard so users can optimize XGBoost's Precision/Recall trade-off instead of being locked to `0.50`.
2. **Weather API Integration:** Incorporate origin/destination meteorological features (precipitation, wind speed, visibility) to lift ROC-AUC beyond schedule-only baselines.
3. **Delay Severity Modeling:** Extend binary prediction to multi-class buckets (`On-Time`, `Minor 15–45 min`, `Severe > 45 min`) or delay-duration regression.
4. **Explainability & Batch Scoring:** Add per-flight **SHAP** contribution plots and batch CSV upload support.

### 🔬 Research Directions

- Scale training beyond the 50,000-row sample toward the full multi-million-row 2024 dataset using out-of-core or GPU training.
- Compare **SMOTE** against native class weighting (`scale_pos_weight` / `class_weight="balanced"`) paired with **probability calibration** (Platt or isotonic scaling).
- Evaluate temporal validation (train on Q1–Q3 2024, test on Q4 2024) to assess seasonal robustness.

---

## 📚 References

### Dataset

- Patil, H. *Flight Delay Dataset — 2024*. Kaggle (sourced from BTS TranStats). [Dataset page](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024)

### Core Papers

- Breiman, L. (2001). *Random Forests*. *Machine Learning*, 45(1), 5–32. [DOI: 10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754) · [DOI: 10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)
- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. *Journal of Artificial Intelligence Research*, 16, 321–357. [DOI: 10.1613/jair.953](https://doi.org/10.1613/jair.953)

### Documentation

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Plotly Python Documentation](https://plotly.com/python/)

---

## 👨‍💻 Contributors

### Project Developer

**Octa Nandika Ardhiansyah** — Machine Learning & Web Application Developer

- NIM: 202510370110197
- Institution: Universitas Muhammadiyah Malang (UMM)
- Course: Machine Learning (Informatics — International Class A)
- GitHub: [@Deonnx](https://github.com/Deonnx)

---

## 🙏 Acknowledgments

- **Hrishit Patil** and the **U.S. Bureau of Transportation Statistics (BTS TranStats)** for compiling and providing the 2024 flight delay dataset on Kaggle.
- The open-source maintainers of **Scikit-learn**, **XGBoost**, **imbalanced-learn**, **Streamlit**, and **Plotly**.
- The **Machine Learning** course and Informatics Laboratory at **Universitas Muhammadiyah Malang (UMM)**.

---

## 📞 Contact

### Project Links

- **Repository:** `https://github.com/Deonnx/flight_delay_prediction`
- **Dataset:** [Flight Delay Dataset — 2024 on Kaggle](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024)
- **Live Demo:** [Flight Delay Prediction on Streamlit Cloud](https://flightdelaypredicti0n.streamlit.app/)
- **Developer:** [Octa Nandika Ardhiansyah — GitHub (@Deonnx)](https://github.com/Deonnx)

---

<div align="center">
  <h3>⭐ Star this repository if you found it helpful!</h3>
  <p>Made for the Machine Learning Project — Universitas Muhammadiyah Malang.</p>
</div>

---

## 📊 Quick Stats

<div align="center">

| Metric | Value |
|---|---|
| Best F1-Score | 38.51% (Random Forest) |
| Best Recall | 42.74% (Random Forest) |
| Best ROC-AUC | 0.6779 (XGBoost) |
| Best Accuracy | 78.80% (XGBoost) |
| Best Precision | 53.42% (XGBoost) |
| Models Compared | 2 (Random Forest & XGBoost) |
| Target Classes | 2 (`On-Time`, `Delayed ≥ 15 min`) |
| Pre-Departure Features | 15 raw/engineered → 205 encoded columns |
| Leakage / Filter Columns Dropped | 18 |
| Sampled Clean Rows | 50,000 (`39,293` On-Time / `10,707` Delayed) |
| Training Rows (After SMOTE) | 62,868 (`31,434` per class) |
| Held-out Test Rows | 10,000 (`7,859` On-Time / `2,141` Delayed) |

</div>

---

**Last Updated:** December 2026