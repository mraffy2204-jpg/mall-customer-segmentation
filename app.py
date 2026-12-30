import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛍️",
    layout="wide",
)

st.title("🛍️ Mall Customer Segmentation")
st.caption("Visualisasi hasil klasterisasi dan prediksi segmen pelanggan baru")


@st.cache_data
def load_csv_data():
  return pd.read_csv("hasil_klaster.csv")


@st.cache_resource
def load_model_bundle():
  return joblib.load("model_klaster.joblib")


try:
  df = load_csv_data()
except Exception as e:
  st.error(f"Gagal membaca `hasil_klaster.csv`: {e}")
  st.stop()

try:
  bundle = load_model_bundle()
except Exception as e:
  st.warning(f"Model `model_klaster.joblib` belum dimuat: {e}")
  bundle = None

cluster_cols = [c for c in df.columns if "cluster" in c.lower() or "klaster" in c.lower()]
cluster_col = cluster_cols[-1] if cluster_cols else df.columns[-1]

st.subheader("1. Ringkasan Data & Hasil Klaster")
col1, col2, col3 = st.columns(3)
col1.metric("Total Pelanggan", len(df))
col2.metric("Jumlah Klaster", df[cluster_col].nunique())
col3.metric("Kolom Target Klaster", cluster_col)

if "Annual Income (k$)" in df.columns and "Spending Score (1-100)" in df.columns:
  st.scatter_chart(
      df,
      x="Annual Income (k$)",
      y="Spending Score (1-100)",
      color=cluster_col,
  )

st.dataframe(df, use_container_width=True)

st.subheader("2. Prediksi Klaster Pelanggan Baru")
if isinstance(bundle, dict):
  st.info(f"Isi bundle model: `{list(bundle.keys())}`")

with st.form("predict_form"):
  age = st.number_input("Age", min_value=15, max_value=100, value=30)
  income = st.number_input(
      "Annual Income (k$)", min_value=1, max_value=300, value=60
  )
  spending = st.number_input(
      "Spending Score (1-100)", min_value=1, max_value=100, value=50
  )
  submitted = st.form_submit_button("Prediksi Klaster")

if submitted:
  if isinstance(bundle, dict):
    model = (
        bundle.get("model")
        or bundle.get("kmeans")
        or bundle.get("estimator")
        or bundle.get("pipeline")
    )
    scaler = bundle.get("scaler")
    features = bundle.get("features") or ["Age", "Annual Income (k$)", "Spending Score (1-100)"]

    row_dict = {
        "Age": age,
        "Annual Income (k$)": income,
        "Spending Score (1-100)": spending,
    }
    X_input = pd.DataFrame(
        [[row_dict.get(f, 0) for f in features]], columns=features
    )
    if scaler is not None:
      X_input = scaler.transform(X_input)
    if model is not None:
      pred = model.predict(X_input)[0]
      st.success(f"Hasil prediksi klaster: **{pred}**")
    else:
      st.warning(
          "Kunci model di dalam `model_klaster.joblib` belum cocok otomatis. "
          f"Kunci yang tersedia: {list(bundle.keys())}"
      )
  elif bundle is not None and hasattr(bundle, "predict"):
    X_input = np.array([[age, income, spending]])
    pred = bundle.predict(X_input)[0]
    st.success(f"Hasil prediksi klaster: **{pred}**")
  else:
    st.warning("Struktur `model_klaster.joblib` perlu disesuaikan dengan isi file-nya.")