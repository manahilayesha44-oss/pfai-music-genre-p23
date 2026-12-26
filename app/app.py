"""Streamlit slider demo for P23 Spotify Popularity Classifier."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import streamlit as st
from src.models import ScratchKNNClassifier

ARTIFACT_PATH = Path("models/artifacts.npz")

st.set_page_config(page_title="P23 Spotify Popularity Classifier", layout="centered")
st.title("Spotify Popularity Classifier (P23)")
st.caption("Adjust audio features to query the NumPy KNN model (educational demo).")

if not ARTIFACT_PATH.exists():
    st.warning("Artifacts not found at models/artifacts.npz. Run src/train.py first.")
    st.stop()

data = np.load(ARTIFACT_PATH, allow_pickle=True)
features = list(data["features"])
lo = data["lo"]
hi = data["hi"]
means = data["mean"]
mu = data["mu"]
sd = data["sd"]
classes = data["classes"]
k = int(data["k"])

inputs: list[float] = []
for feat, low, high, default_val in zip(features, lo, hi, means):
    step = float((high - low) / 100.0) if high > low else 0.01
    val = st.slider(
        label=feat,
        min_value=float(low),
        max_value=float(high),
        value=float(np.clip(default_val, low, high)),
        step=step,
    )
    inputs.append(float(val))

x_raw = np.asarray(inputs, dtype=np.float64)[None, :]
if not np.all(np.isfinite(x_raw)):
    st.error("Invalid feature values detected.")
    st.stop()

x_scaled = (x_raw - mu) / sd
model = ScratchKNNClassifier(k=k, metric="euclidean").fit(data["X_train_s"], data["y_train"])
pred_idx = int(model.predict(x_scaled)[0])

st.success(f"Predicted class: **{classes[pred_idx]}** (k={k}, Euclidean, scaled)")
st.info(
    "Limitations: Popularity thresholds are arbitrary, audio features alone miss "
    "artist/marketing effects, and predictions are not for editorial or licensing decisions."
)
