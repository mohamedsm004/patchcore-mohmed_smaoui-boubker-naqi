import os
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="LightShift-PatchCore Dashboard", layout="wide")
st.title("LightShift-PatchCore — Lighting Shift & Drift Dashboard")

try:
    health = requests.get(f"{API_URL}/health", timeout=5).json()
    models = health.get("loaded_models", ["wood", "bottle", "tile", "fruit_jelly", "vial"])
except Exception as exc:
    st.error(f"Could not reach API at {API_URL}/health: {exc}")
    models = ["wood", "bottle", "tile", "fruit_jelly", "vial"]

if "drift_history" not in st.session_state:
    st.session_state.drift_history = []

with st.sidebar:
    st.header("Inspection Controls")
    lighting = st.selectbox(
        "Lighting / Shift Condition",
        [
            "reference_lighting",
            "low_brightness",
            "high_brightness",
            "gamma_shift",
            "color_temp_shift",
            "directional_shadow",
            "mvtec_ad2_external",
        ],
    )
    baseline_key = st.selectbox("Baseline / Reference Model", models, index=models.index("wood") if "wood" in models else 0)
    proposed_candidates = [m for m in ["wood_patchcore_bundle", "fruit_jelly", "vial"] if m in models] + models
    proposed_key = st.selectbox("Proposed / Target Model", proposed_candidates, index=0)
    method = st.selectbox("Thresholding Method", ["b1+b3", "b2a+b3", "b3_only", "vanilla"])

uploaded = st.file_uploader("Upload an inspection image (PNG/JPG)", type=["png", "jpg", "jpeg"])

def call_predict(model_key: str) -> dict:
    files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/png")}
    resp = requests.post(
        f"{API_URL}/predict",
        params={"model_key": model_key, "method": method},
        files=files,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()

if uploaded is not None and st.button("Run Side-by-Side Evaluation", type="primary"):
    col1, col2 = st.columns(2)
    try:
        res_base = call_predict(baseline_key)
        res_prop = call_predict(proposed_key)

        for idx, (col, label, res) in enumerate(
            [
                (col1, f"Baseline ({baseline_key})", res_base),
                (col2, f"Proposed ({proposed_key})", res_prop),
            ]
        ):
            with col:
                st.subheader(label)
                st.metric("Anomaly Score", f"{res['anomaly_score']:.4f}")
                thresh_str = f"{res['threshold']:.4f}" if res.get("threshold") is not None else "N/A"
                st.metric("Threshold", thresh_str)
                st.write(f"**Is Anomaly:** `{res.get('is_anomaly')}`")
                st.write(f"**Latency:** `{res.get('latency_ms')} ms` | **Bank:** `{res.get('memory_bank_rows')} × {res.get('memory_bank_dim')}`")

        st.session_state.drift_history.append(
            {
                "sample": uploaded.name,
                "lighting": lighting,
                "baseline_model": baseline_key,
                "baseline_score": res_base["anomaly_score"],
                "baseline_threshold": res_base.get("threshold"),
                "proposed_model": proposed_key,
                "proposed_score": res_prop["anomaly_score"],
                "proposed_threshold": res_prop.get("threshold"),
            }
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.subheader("Score Drift Across Evaluated Samples")
if st.session_state.drift_history:
    df = pd.DataFrame(st.session_state.drift_history)
    st.dataframe(df, use_container_width=True)
    chart_cols = [c for c in ["baseline_score", "baseline_threshold", "proposed_score", "proposed_threshold"] if c in df.columns]
    st.line_chart(df[chart_cols])
else:
    st.info("Run one or more evaluations above to populate the score-drift table and chart.")
