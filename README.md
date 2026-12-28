# ✈️ Flight Delay Prediction
### Machine Learning-Based Flight Delay Classification Using XGBoost and Random Forest

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://<nama-app>.streamlit.app/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-FF6600)](https://xgboost.readthedocs.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Flight%20Data%202024-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<div align="center">
  <img src="https://img.shields.io/badge/Best%20F1--Score-TBD-brightgreen" alt="Best F1-Score">
  <img src="https://img.shields.io/badge/Best%20ROC--AUC-TBD-0EA5E9" alt="Best ROC-AUC">
  <img src="https://img.shields.io/badge/Models-2-blue" alt="Two ensemble models">
  <img src="https://img.shields.io/badge/Classes-2-purple" alt="Two classes">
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
- [License](#-license)
- [Acknowledgments](#-acknowledgments)
- [Contact](#-contact)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

**Flight Delay Prediction** is an interactive web application built with **Streamlit** to estimate whether a scheduled commercial flight will arrive on time or be delayed using **pre-departure information only**. It directly compares two tree-based ensemble paradigms on tabular aviation data: **Random Forest (Bagging)** and **XGBoost (Gradient Boosting)**.

Flight delays affect airline operating costs, passenger connections, and airport throughput. Beyond predicting delay risk side by side, this project demonstrates disciplined tabular ML engineering—explicitly preventing **data leakage** by excluding post-departure columns, applying **SMOTE** exclusively to the training partition, and evaluating models on an untouched held-out test set.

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
- **50,000 clean rows** sampled across all 12 months of 2024 from the 7M+ row Kaggle BTS-derived dataset.
- Strict **anti-leakage feature design**: 15 pre-departure features retained, 18 post-departure/filter columns dropped.
- Leakage-free preprocessing (`ColumnTransformer` + train-only `SMOTE`) and reproducible `random_state = 42`.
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
| Full Source File | `flight_data_2024.csv` (~7M+ rows, 35 columns) |
| Sampled Clean Dataset | **50,000 rows** (chunked across Jan–Dec 2024; `cancelled == 0`, `diverted == 0`) |
| Dataset License | CC0 |
| Target Classes | **2** (`0` = On-Time, `1` = Delayed ≥ 15 min) |
| Features Used | **15** pre-departure features (12 raw + 3 engineered) |
| Split Strategy | Stratified 80 / 20 (`random_state = 42`) |

> The bundled `flight_data_2024_sample.csv` file on Kaggle (10,000 rows) is **not** used because it falls below the project's 20,000-row minimum threshold. Instead, 50,000 clean rows are drawn evenly across the full 2024 file via chunked reading in Colab.

### Class Distribution

> Fill in the exact class counts from `models/metadata.json` or the **Dataset & Anti-Leakage** tab in the Streamlit app.

| Split | On-Time (`0`) | Delayed (`1`) | Total |
|---|---:|---:|---:|
| Training (before SMOTE) | — | — | 40,000 |
| Training (after SMOTE, if triggered) | — | — | — |
| Held-out Testing (untouched) | — | — | 10,000 |
| **Total Sampled (Original)** | **—** | **—** | **50,000** |

### 📈 Data Distribution Visualization

```text
Training (raw)   80%  ████████████████████████████████  40,000
Testing          20%  ████████                          10,000
```

### ⚖️ Feature Selection & Anti-Leakage Strategy

To prevent the model from "cheating" with values unavailable before takeoff, columns are split strictly by availability at booking/schedule time:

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

All models share the exact same train-test split and fitted `ColumnTransformer` to ensure a fair, reproducible comparison.

```text
Kaggle Flight Delay Dataset — 2024 (~7M+ rows)
    ↓
Chunked Balanced Sampling Across Months (50,000 clean rows)
    ↓
Feature Engineering (dep_hour, arr_hour, is_weekend) & Leakage Column Removal
    ↓
Stratified Train-Test Split (80% Train / 20% Test, random_state=42)
    ↓
ColumnTransformer Fit on Train Only (StandardScaler + OneHotEncoder)
    ↓
Conditional Train-Only SMOTE (if minority class < 40%)
    ↓
Model Training (Random Forest & XGBoost) → Held-out Test Evaluation
```

### Preprocessing Configuration

| Feature Group | Columns | Transformer |
|---|---|---|
| Numerical (10) | `month`, `day_of_month`, `day_of_week`, `crs_dep_time`, `crs_arr_time`, `crs_elapsed_time`, `distance`, `dep_hour`, `arr_hour`, `is_weekend` | `StandardScaler()` |
| Categorical — Low Cardinality (1) | `op_unique_carrier` | `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` |
| Categorical — High Cardinality (4) | `origin`, `origin_state_nm`, `dest`, `dest_state_nm` | `OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=45, sparse_output=False)` |
| Class Balancing | Training split only | `SMOTE(random_state=42)` when minority ratio `< 40%` |

The fitted preprocessor is serialized to [`models/preprocessor.pkl`](models/preprocessor.pkl) via `joblib`, ensuring identical transformations during Streamlit inference. Limiting high-cardinality encoders to `max_categories=45` keeps memory usage and serialized artifact size practical for Streamlit Community Cloud.

---

## 🏗️ Models Architecture

### 1️⃣ Random Forest (`RandomForestClassifier` — Bagging)

Random Forest serves as the bagging ensemble baseline, constructing independent decision trees on bootstrapped training samples with random feature subsets and aggregating predictions by voting/probability averaging.

**Pipeline Overview:**

```text
Preprocessed Feature Matrix (X_train_proc)
    ↓
Bootstrap Sampling + Random Feature Subsets (150 Trees in Parallel)
    ↓
Decision Trees (max_depth=14, min_samples_leaf=5)
    ↓
Soft Probability Averaging across Ensemble
    ↓
Binary Prediction (0 = On-Time, 1 = Delayed)
```

**Key Features:**
- Strong resistance to noise and variance via parallel bagging.
- Depth and leaf regularization (`max_depth=14`, `min_samples_leaf=5`) prevent overly large trees and keep artifact size compact.

**Training Configuration:**
- `n_estimators = 150`
- `max_depth = 14`
- `min_samples_leaf = 5`
- `random_state = 42`, `n_jobs = -1`
- Saved Artifact: [`models/model_rf.pkl`](models/model_rf.pkl) (`joblib`, `compress=3`)

---

### 2️⃣ XGBoost (`XGBClassifier` — Gradient Boosting)

XGBoost builds shallow decision trees sequentially, where each new tree optimizes the residual gradient errors left by the preceding ensemble with L1/L2 regularization and subsampling.

**Pipeline Overview:**

```text
Preprocessed Feature Matrix (X_train_proc)
    ↓
Sequential Boosted Trees (250 Rounds, learning_rate=0.07)
    ↓
Regularized Splits (max_depth=6, subsample=0.8, colsample_bytree=0.8)
    ↓
Log-Loss Optimization (eval_metric="logloss")
    ↓
Sigmoid Probability → Binary Prediction (0 = On-Time, 1 = Delayed)
```

**Key Features:**
- Sequential residual correction captures non-linear schedule and route interactions effectively on tabular data.
- Row (`subsample=0.8`) and feature (`colsample_bytree=0.8`) subsampling help reduce overfitting.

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

Evaluated on the exact same untouched held-out test set of **10,000 flights** (no SMOTE applied).

> Copy exact figures from `models/metadata.json` or the **Evaluasi & Perbandingan** tab inside the Streamlit app.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest (Bagging) | — | — | — | — | — |
| XGBoost (Gradient Boosting) | — | — | — | — | — |

### 📈 Metric Selection Guide

Because scheduled flights are typically skewed toward on-time arrivals, **Accuracy alone can be misleading** (a naive model predicting `On-Time` for every flight still scores high accuracy while catching zero delays). Therefore, **F1-Score** and **ROC-AUC** serve as the primary evaluation benchmarks alongside Accuracy, Precision, and Recall.

Interactive Plotly charts comparing metrics, confusion matrices, and **Top 12 Feature Importances** are available inside the **Evaluasi & Perbandingan** tab of the web app and in `flight_delay_training.ipynb`.

### ⚡ Structural & Artifact Comparison

| Aspect | Random Forest | XGBoost |
|---|---|---|
| Ensemble Paradigm | Bagging (parallel, independent trees) | Boosting (sequential error-correcting trees) |
| Number of Trees | 150 (`max_depth=14`) | 250 (`max_depth=6`, `lr=0.07`) |
| Serialization Format | `models/model_rf.pkl` (`joblib`, compressed) | `models/model_xgb.json` (native JSON) |
| Primary Strength | Low variance, robust baseline | High expressive power on tabular interactions |

---

## 🔍 Error Analysis & Limitations

### Confusion Matrix Summary (10,000 Held-out Test Flights)

> Copy exact counts from the Confusion Matrix view in `flight_delay_training.ipynb` or the app's **Evaluasi & Perbandingan** tab.

| Model | True Negative (On-Time ✓) | False Positive (False Alarm) | False Negative (Missed Delay) | True Positive (Delayed ✓) |
|---|---:|---:|---:|---:|
| Random Forest | — | — | — | — |
| XGBoost | — | — | — | — |

### How to Interpret the Confusion Matrix

- **True Positive (Delayed ✓):** Actual delayed flight correctly flagged before takeoff.
- **False Negative (Missed Delay):** Actual delayed flight mistakenly predicted as on-time — costly for tight connections.
- **False Positive (False Alarm):** Actual on-time flight flagged as delayed — may trigger unnecessary buffer planning.
- **True Negative (On-Time ✓):** Actual on-time flight correctly predicted as on-time.

### ⚠️ Evaluation Limitations

- **No Real-Time Operational Signals:** Pre-departure features exclude live weather radar, airport congestion, air-traffic control ground stops, and incoming aircraft late arrivals, placing a natural ceiling on predictive accuracy.
- **Sampled Snapshot:** Training uses 50,000 rows from the 2024 U.S. BTS dataset rather than all 7M+ rows; performance on other years or non-U.S. carriers is not evaluated.
- **High-Cardinality Grouping:** Less frequent airports and states beyond the top 45 categories are grouped as infrequent by `OneHotEncoder(max_categories=45)`.
- **SMOTE Probability Shift:** When training is resampled with SMOTE, predicted probabilities reflect the balanced training prior and may not be strictly calibrated to real-world delay base rates.

---

## 📊 Comprehensive Model Comparison

### Strengths & Weaknesses

| Model | Strengths | Weaknesses | Suggested Use |
|---|---|---|---|
| **Random Forest (Bagging)** | Simple to tune; resilient to noisy tabular features; interpretable baseline | Deeper trees require larger serialized pickle files; weaker residual refinement | Reliable baseline & side-by-side comparison |
| **XGBoost (Gradient Boosting)** | Captures complex interactions via sequential boosting; portable native JSON format | More sensitive to hyperparameter tuning and class imbalance noise | Primary tabular delay-risk predictor |

### 🏆 Model Selection

- **Default comparison mode:** Both models run side by side on every user query inside the Streamlit app so predictions and probabilities can be inspected together.
- **Top-performing model (from `models/metadata.json`):** *(state winner by F1-Score & ROC-AUC once filled in)*

---

## 🎨 Key Features

The Streamlit application (`app.py`) uses a custom **dark-mode interface with orange accents** (`.streamlit/config.toml`) and is organized into three main tabs:

### 1. 🛫 Delay Prediction (`Prediksi Delay`)
- Interactive pre-departure flight form (airline, origin/destination airports with automatic state lookup, month/day/day-of-week, scheduled departure & arrival times, elapsed duration, and distance).
- Displays **Random Forest and XGBoost predictions side by side** with delay probability metrics and status indicators.

### 2. 📈 Evaluation & Comparison (`Evaluasi & Perbandingan`)
- Full test-set metric table (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`).
- Interactive Plotly grouped bar chart, Confusion Matrix heatmaps, and Top 12 Feature Importance visualizations.

### 3. 🗂️ Dataset & Anti-Leakage (`Dataset & Anti-Leakage`)
- Class distribution summary before and after SMOTE resampling.
- Transparent listing of the 15 retained pre-departure features, the 18 excluded leakage columns, and the exact training library versions logged in `models/metadata.json`.

---

## 🚀 Installation

### Prerequisites

- **Python 3.12** (recommended to match Streamlit Community Cloud default runtime).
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

3. Run all cells sequentially to perform chunked sampling, EDA, preprocessing, SMOTE balancing (train only), training, evaluation, and artifact export (`metadata.json`, `model_rf.pkl`, `model_xgb.json`, `preprocessor.pkl`).
4. Note that `imbalanced-learn`, `kagglehub`, and `matplotlib` are used only during training and excluded from deployment `requirements.txt` to keep cloud builds lightweight.

---

## 🌐 Live Demo

### 🚀 Try Flight Delay Prediction Online

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://<nama-app>.streamlit.app/)

**Public demo:** [Flight Delay Prediction — Streamlit Community Cloud](https://<nama-app>.streamlit.app/)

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

*(Raw CSV datasets and `.venv/` are intentionally excluded from version control via `.gitignore`.)*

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

1. Integrate historical/forecast **weather API features** (precipitation, wind speed, visibility) for origin and destination airports.
2. Add **delay-duration regression** or multi-class severity buckets (`On-Time`, `Minor 15–45 min`, `Severe > 45 min`).
3. Include **SHAP explanations** per individual prediction inside the Streamlit dashboard.
4. Add **batch CSV upload** so users can score multiple scheduled flights at once.

### 🔬 Research Directions

- Scale training beyond the 50,000-row sample toward the full 7M+ row dataset using memory-efficient out-of-core or GPU training.
- Compare **SMOTE** vs. native class weighting (`scale_pos_weight` / `class_weight="balanced"`) with **probability calibration** (Platt / isotonic scaling).
- Evaluate temporal validation (train on Q1–Q3 2024, test on Q4 2024) to measure seasonal robustness.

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

## 📝 License

The source code of this project is intended to be distributed under the **MIT License** (add a `LICENSE` file if publishing under MIT). The underlying Kaggle **Flight Delay Dataset — 2024** is distributed under the **CC0** license.

---

## 🙏 Acknowledgments

- **Hrishit Patil** and the **U.S. Bureau of Transportation Statistics (BTS TranStats)** for compiling and providing the 2024 flight delay dataset on Kaggle.
- The open-source maintainers of **Scikit-learn**, **XGBoost**, **imbalanced-learn**, **Streamlit**, and **Plotly**.
- The **Machine Learning** course and Informatics Laboratory at **Universitas Muhammadiyah Malang (UMM)**.

---

## 📞 Contact

### Project Links

- **Repository:** `https://github.com/Deonnx/<nama-repo>`
- **Dataset:** [Flight Delay Dataset — 2024 on Kaggle](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024)
- **Live Demo:** `https://<nama-app>.streamlit.app/`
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
| Best F1-Score | — |
| Best ROC-AUC | — |
| Best Accuracy | — |
| Models Compared | 2 (Random Forest & XGBoost) |
| Target Classes | 2 (`On-Time`, `Delayed ≥ 15 min`) |
| Pre-Departure Features | 15 (12 raw + 3 engineered) |
| Leakage / Filter Columns Dropped | 18 |
| Sampled Clean Rows | 50,000 (Jan–Dec 2024) |
| Held-out Test Rows | 10,000 (20% stratified) |

</div>

---

**Last Updated:** December 2026