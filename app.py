import json
from datetime import time as dt_time
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Flight Delay Prediction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark mode + aksen oranye + button-style radio di sidebar
st.markdown(
    """
    <style>
    .stApp { background-color: #0A0A0A; }
    section[data-testid="stSidebar"] { background-color: #111111; border-right: 1px solid #262626; }
    .badge {
        display: inline-block; padding: 4px 12px; border-radius: 999px;
        background: rgba(255, 122, 0, 0.14); border: 1px solid #FF7A00;
        color: #FF9A3C; font-size: 11px; font-weight: 600; letter-spacing: 0.06em;
        margin-bottom: 10px;
    }
    .result-card {
        background-color: #141414; border: 1px solid #2A2A2A; border-radius: 12px;
        padding: 20px; margin-bottom: 10px;
    }
    .result-ontime { border-left: 5px solid #22C55E; }
    .result-delayed { border-left: 5px solid #FF7A00; }
    .result-title { font-size: 13px; color: #A3A3A3; margin-bottom: 4px; text-transform: uppercase; }
    .result-status-ok { font-size: 26px; font-weight: 700; color: #4ADE80; margin: 0; }
    .result-status-late { font-size: 26px; font-weight: 700; color: #FF9A3C; margin: 0; }
    /* Button-style radio sidebar */
    div[role="radiogroup"] label {
        background-color: #181818; border: 1px solid #2A2A2A; border-radius: 8px;
        padding: 9px 12px; margin-bottom: 6px; width: 100%; cursor: pointer;
    }
    div[role="radiogroup"] label:has(input:checked) {
        background-color: rgba(255, 122, 0, 0.16); border-color: #FF7A00;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


@st.cache_resource
def load_artifacts():
    with open(MODELS_DIR / "metadata.json", "r") as f:
        meta = json.load(f)
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    rf_model = joblib.load(MODELS_DIR / "model_rf.pkl")
    xgb_model = XGBClassifier()
    xgb_model.load_model(str(MODELS_DIR / "model_xgb.json"))
    return preprocessor, rf_model, xgb_model, meta


preprocessor, rf_model, xgb_model, meta = load_artifacts()

MONTH_NAMES = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember",
}
DAY_NAMES = {
    1: "Senin", 2: "Selasa", 3: "Rabu", 4: "Kamis",
    5: "Jumat", 6: "Sabtu", 7: "Minggu",
}

with st.sidebar:
    st.markdown('<span class="badge">TRANSPORTATION • TABULAR ML</span>', unsafe_allow_html=True)
    st.title("Flight Delay Prediction")
    st.caption("Perbandingan Random Forest (Bagging) dan XGBoost (Boosting) pada dataset BTS 2024.")
    page = st.radio(
        "Navigasi",
        ["Prediksi Delay", "Evaluasi & Perbandingan", "Dataset & Anti-Leakage"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(
        f"Dataset: {meta['clean_rows']:,} baris bersih • "
        f"{meta['feature_count']} fitur pra-keberangkatan"
    )


def render_model_card(title: str, subtitle: str, pred: int, prob_delay: float):
    is_late = pred == 1
    card_cls = "result-delayed" if is_late else "result-ontime"
    status_cls = "result-status-late" if is_late else "result-status-ok"
    status_txt = "DELAYED (≥ 15 menit)" if is_late else "ON-TIME (< 15 menit)"
    conf = prob_delay if is_late else (1.0 - prob_delay)
    st.markdown(
        f"""
        <div class="result-card {card_cls}">
            <div class="result-title">{title} — {subtitle}</div>
            <p class="{status_cls}">{status_txt}</p>
            <p style="color:#D4D4D4; margin:8px 0 0 0;">
                Probabilitas Delay: <strong>{prob_delay * 100:.1f}%</strong> &nbsp;|&nbsp;
                Keyakinan Prediksi: <strong>{conf * 100:.1f}%</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(prob_delay, 0.0), 1.0))


def style_dark_fig(fig, height=340):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#141414",
        plot_bgcolor="#141414",
        font=dict(color="#F3F4F6"),
        height=height,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


if page == "Prediksi Delay":
    st.header("Prediksi Keterlambatan Penerbangan")
    st.caption("Masukkan informasi jadwal penerbangan pra-keberangkatan untuk membandingkan prediksi kedua model secara langsung.")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            carrier = st.selectbox("Maskapai (Carrier Code)", meta["carriers"])
            origin = st.selectbox("Bandara Asal (Origin)", meta["origins"])
            origin_state = meta["origin_to_state"].get(origin, "Unknown")
            st.caption(f"State Asal (otomatis): **{origin_state}**")
            dest = st.selectbox("Bandara Tujuan (Dest)", meta["dests"], index=min(1, len(meta["dests"]) - 1))
            dest_state = meta["dest_to_state"].get(dest, "Unknown")
            st.caption(f"State Tujuan (otomatis): **{dest_state}**")

        with c2:
            month = st.selectbox("Bulan", list(MONTH_NAMES.keys()), format_func=lambda m: f"{m} - {MONTH_NAMES[m]}")
            day_of_month = st.slider("Tanggal", 1, 31, 15)
            day_of_week = st.selectbox("Hari", list(DAY_NAMES.keys()), format_func=lambda d: f"{d} - {DAY_NAMES[d]}")
            st.caption(f"Status Weekend: **{'Ya' if day_of_week in (6, 7) else 'Tidak'}**")

        with c3:
            dep_t = st.time_input("Jam Berangkat Terjadwal", value=dt_time(8, 30))
            arr_t = st.time_input("Jam Tiba Terjadwal", value=dt_time(11, 0))
            crs_elapsed = st.number_input(
                "Estimasi Durasi (menit)",
                min_value=15.0,
                max_value=720.0,
                value=float(meta["num_stats"]["crs_elapsed_time"]["median"]),
                step=5.0,
            )
            distance = st.number_input(
                "Jarak Tempuh (mil)",
                min_value=20.0,
                max_value=5200.0,
                value=float(meta["num_stats"]["distance"]["median"]),
                step=10.0,
            )

        submitted = st.form_submit_button("Prediksi Keterlambatan", type="primary", width="stretch")

    if submitted:
        if origin == dest:
            st.warning("Bandara asal dan tujuan sama — pastikan rute penerbangan yang dimasukkan sudah benar.")

        row = {
            "month": int(month),
            "day_of_month": int(day_of_month),
            "day_of_week": int(day_of_week),
            "crs_dep_time": int(dep_t.hour * 100 + dep_t.minute),
            "crs_arr_time": int(arr_t.hour * 100 + arr_t.minute),
            "crs_elapsed_time": float(crs_elapsed),
            "distance": float(distance),
            "dep_hour": int(dep_t.hour),
            "arr_hour": int(arr_t.hour),
            "is_weekend": int(day_of_week in (6, 7)),
            "op_unique_carrier": carrier,
            "origin": origin,
            "origin_state_nm": origin_state,
            "dest": dest,
            "dest_state_nm": dest_state,
        }
        input_df = pd.DataFrame([row])[meta["all_features"]]

        with st.spinner("Menghitung prediksi dengan Random Forest dan XGBoost..."):
            X_in = preprocessor.transform(input_df)
            rf_pred = int(rf_model.predict(X_in)[0])
            rf_prob = float(rf_model.predict_proba(X_in)[0][1])
            xgb_pred = int(xgb_model.predict(X_in)[0])
            xgb_prob = float(xgb_model.predict_proba(X_in)[0][1])

        st.subheader("Hasil Prediksi Berdampingan")
        col_rf, col_xgb = st.columns(2)
        with col_rf:
            render_model_card("Random Forest", "Bagging", rf_pred, rf_prob)
        with col_xgb:
            render_model_card("XGBoost", "Boosting", xgb_pred, xgb_prob)

        if rf_pred != xgb_pred:
            st.info(
                "Kedua model memberi keputusan berbeda karena perbedaan pendekatan *bagging* (voting paralel) "
                "vs *boosting* (koreksi error sekuensial) pada batas probabilitas 50%."
            )

        fig_prob = go.Figure(
            go.Bar(
                x=[rf_prob * 100, xgb_prob * 100],
                y=["Random Forest", "XGBoost"],
                orientation="h",
                marker_color=["#38BDF8", "#FF7A00"],
                text=[f"{rf_prob * 100:.1f}%", f"{xgb_prob * 100:.1f}%"],
                textposition="outside",
            )
        )
        fig_prob.add_vline(x=50, line_dash="dash", line_color="#A3A3A3", annotation_text="Threshold 50%")
        fig_prob.update_layout(
            title="Perbandingan Probabilitas Delay (%)",
            xaxis=dict(range=[0, 108], title="Probabilitas Delayed (%)"),
        )
        st.plotly_chart(style_dark_fig(fig_prob, height=230), width="stretch")

elif page == "Evaluasi & Perbandingan":
    st.header("Evaluasi & Perbandingan Model")
    rf_m, xgb_m = meta["rf_metrics"], meta["xgb_metrics"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Data Bersih", f"{meta['clean_rows']:,}")
    k2.metric("Jumlah Fitur", f"{meta['feature_count']} ({meta['raw_feature_count']} raw + 3 eng)")
    k3.metric("F1-Score RF", f"{rf_m['f1'] * 100:.2f}%")
    k4.metric("F1-Score XGBoost", f"{xgb_m['f1'] * 100:.2f}%")

    comp_df = pd.DataFrame([
        {
            "Model": "Random Forest (Bagging)",
            "Accuracy": f"{rf_m['accuracy'] * 100:.2f}%",
            "Precision": f"{rf_m['precision'] * 100:.2f}%",
            "Recall": f"{rf_m['recall'] * 100:.2f}%",
            "F1-Score": f"{rf_m['f1'] * 100:.2f}%",
            "ROC-AUC": f"{rf_m['roc_auc']:.4f}",
        },
        {
            "Model": "XGBoost (Boosting)",
            "Accuracy": f"{xgb_m['accuracy'] * 100:.2f}%",
            "Precision": f"{xgb_m['precision'] * 100:.2f}%",
            "Recall": f"{xgb_m['recall'] * 100:.2f}%",
            "F1-Score": f"{xgb_m['f1'] * 100:.2f}%",
            "ROC-AUC": f"{xgb_m['roc_auc']:.4f}",
        },
    ])
    st.dataframe(comp_df, width="stretch", hide_index=True)

    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    fig_cmp = go.Figure(
        data=[
            go.Bar(name="Random Forest", x=metric_labels, y=[rf_m[k] for k in metric_keys], marker_color="#38BDF8"),
            go.Bar(name="XGBoost", x=metric_labels, y=[xgb_m[k] for k in metric_keys], marker_color="#FF7A00"),
        ]
    )
    fig_cmp.update_layout(barmode="group", yaxis=dict(range=[0, 1.05]), title="Perbandingan Metrik (Test Set Asli)")
    st.plotly_chart(style_dark_fig(fig_cmp, height=340), width="stretch")

    cm_c1, cm_c2 = st.columns(2)
    for col, title, cm_vals in [
        (cm_c1, "Confusion Matrix — Random Forest", rf_m["cm"]),
        (cm_c2, "Confusion Matrix — XGBoost", xgb_m["cm"]),
    ]:
        with col:
            fig_cm = px.imshow(
                cm_vals,
                text_auto=True,
                x=["Pred On-Time", "Pred Delayed"],
                y=["Actual On-Time", "Actual Delayed"],
                color_continuous_scale=[[0.0, "#1C1C1C"], [1.0, "#FF7A00"]],
                title=title,
            )
            fig_cm.update_coloraxes(showscale=False)
            st.plotly_chart(style_dark_fig(fig_cm, height=320), width="stretch")

    fi_c1, fi_c2 = st.columns(2)
    for col, title, fi_list, bar_color in [
        (fi_c1, "Top 12 Feature Importance — Random Forest", meta["top_features_rf"], "#38BDF8"),
        (fi_c2, "Top 12 Feature Importance — XGBoost", meta["top_features_xgb"], "#FF7A00"),
    ]:
        with col:
            fi_df = pd.DataFrame(fi_list).sort_values("importance", ascending=True)
            fig_fi = px.bar(fi_df, x="importance", y="feature", orientation="h", title=title)
            fig_fi.update_traces(marker_color=bar_color)
            st.plotly_chart(style_dark_fig(fig_fi, height=370), width="stretch")

else:
    st.header("Tentang Dataset & Pencegahan Data Leakage")
    st.markdown(f"**Sumber Dataset:** [{meta['dataset_name']} (Kaggle)]({meta['dataset_url']})")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Distribusi Kelas & Balancing")
        dist_df = pd.DataFrame([
            {
                "Split": "Total Sampel",
                "On-Time (0)": meta["class_counts_full"].get("0", 0),
                "Delayed (1)": meta["class_counts_full"].get("1", 0),
            },
            {
                "Split": "Train (Sebelum SMOTE)",
                "On-Time (0)": meta["class_counts_train_before"].get("0", 0),
                "Delayed (1)": meta["class_counts_train_before"].get("1", 0),
            },
            {
                "Split": "Train (Sesudah SMOTE)",
                "On-Time (0)": meta["class_counts_train_after"].get("0", 0),
                "Delayed (1)": meta["class_counts_train_after"].get("1", 0),
            },
            {
                "Split": "Test (Tetap Asli)",
                "On-Time (0)": meta["class_counts_test"].get("0", 0),
                "Delayed (1)": meta["class_counts_test"].get("1", 0),
            },
        ])
        st.dataframe(dist_df, width="stretch", hide_index=True)
        st.caption(f"SMOTE diterapkan pada data training saja: **{'Ya' if meta['smote_applied'] else 'Tidak'}**.")

    with c2:
        st.subheader("Versi Library Saat Training")
        ver_df = pd.DataFrame([{"Library": k, "Versi": v} for k, v in meta["versions"].items()])
        st.dataframe(ver_df, width="stretch", hide_index=True)

    st.subheader(f"15 Fitur Pra-Keberangkatan yang Dipakai ({meta['encoded_feature_count']} setelah encoding)")
    st.code(", ".join(meta["all_features"]), language="text")

    st.subheader("Kolom Data Leakage & Filter yang Sengaja Dibuang")
    st.write("Kolom berikut hanya diketahui saat/setelah pesawat berangkat atau mendarat sehingga **tidak boleh** dipakai untuk prediksi realistis:")
    st.code(", ".join(meta["dropped_leakage_cols"]), language="text")