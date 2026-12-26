"""Spotify-inspired Streamlit demo for P23 Music Genre Classifier."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from src.models import ScratchKNNClassifier

ARTIFACT_PATH = Path("models/artifacts.npz")

st.set_page_config(
    page_title="P23 Spotify Genre Classifier",
    page_icon="🎵",
    layout="wide",
)

# --- Custom Spotify-inspired Dark Theme CSS ---
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #121212 0%, #181818 55%, #0d1610 100%);
        color: #FFFFFF;
    }
    .hero-card {
        background: linear-gradient(135deg, #1DB954 0%, #127a37 55%, #191414 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-sub {
        font-size: 1rem;
        color: #E8F8EE;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .result-card {
        background: #202020;
        border: 1px solid #1DB954;
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        box-shadow: 0 6px 20px rgba(29, 185, 84, 0.15);
    }
    .result-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #1DB954;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .result-genre {
        font-size: 2.3rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0;
    }
    .pill {
        display: inline-block;
        background: #282828;
        color: #B3B3B3;
        border: 1px solid #3A3A3A;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        margin-right: 0.4rem;
        margin-top: 0.6rem;
    }
    .note-box {
        background: #1B2226;
        border-left: 4px solid #1DB954;
        padding: 0.85rem 1.1rem;
        border-radius: 8px;
        color: #D1D5DB;
        font-size: 0.88rem;
        margin-top: 1rem;
    }
    div.stSlider > div[data-baseweb="slider"] div[role="slider"] {
        background-color: #1DB954 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-card">
        <p class="hero-title">Spotify Music Genre Classifier</p>
        <p class="hero-sub">
            P23 · Programming for AI (AI2203) · From-Scratch NumPy KNN Studio
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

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
X_train_s = data["X_train_s"]
y_train = data["y_train"]
k = int(data["k"])

# --- Sidebar: Quick Presets & Model Info ---
st.sidebar.markdown("### 🎛️ Quick Vibe Presets")
st.sidebar.caption("Jump to a realistic audio profile for live demos:")

PRESETS: dict[str, dict[str, float]] = {
    "Custom / Dataset Mean": {},
    "🔥 High-Energy Dance / EDM": {
        "danceability": 0.82,
        "energy": 0.90,
        "loudness": -4.5,
        "speechiness": 0.08,
        "acousticness": 0.04,
        "valence": 0.68,
        "tempo": 128.0,
    },
    "🎹 Chill Acoustic / Folk": {
        "danceability": 0.45,
        "energy": 0.22,
        "loudness": -14.5,
        "speechiness": 0.04,
        "acousticness": 0.88,
        "valence": 0.35,
        "tempo": 92.0,
    },
    "🎤 Rap / Spoken Groove": {
        "danceability": 0.78,
        "energy": 0.68,
        "loudness": -6.0,
        "speechiness": 0.34,
        "acousticness": 0.12,
        "valence": 0.55,
        "tempo": 98.0,
    },
}

preset_choice = st.sidebar.radio("Choose a preset", list(PRESETS.keys()))
active_preset = PRESETS[preset_choice]

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Model Specs")
st.sidebar.metric("Neighbors (k)", str(k))
st.sidebar.metric("Classes", str(len(classes)))
st.sidebar.metric("Training Samples", f"{len(y_train):,}")
st.sidebar.caption("Distance: Euclidean · Scaler: NumPy Z-score")

# --- Main Two-Column Layout ---
left_col, right_col = st.columns([1.15, 1.0], gap="large")

with left_col:
    st.markdown("### 🎚️ Audio Feature Controls")
    slider_cols = st.columns(2)
    inputs: list[float] = []
    for idx, (feat, low, high, default_val) in enumerate(zip(features, lo, hi, means)):
        target_val = active_preset.get(feat, float(default_val))
        step = float((high - low) / 100.0) if high > low else 0.01
        label = feat.replace("_", " ").title()
        with slider_cols[idx % 2]:
            val = st.slider(
                label=label,
                min_value=float(low),
                max_value=float(high),
                value=float(np.clip(target_val, low, high)),
                step=step,
                key=f"slider_{preset_choice}_{feat}",
            )
            inputs.append(float(val))

x_raw = np.asarray(inputs, dtype=np.float64)[None, :]
if not np.all(np.isfinite(x_raw)):
    st.error("Invalid feature values detected.")
    st.stop()

x_scaled = (x_raw - mu) / sd

# Predict using ScratchKNNClassifier + inspect top neighbor votes
model = ScratchKNNClassifier(k=k, metric="euclidean").fit(X_train_s, y_train)
pred_idx = int(model.predict(x_scaled)[0])

dists = np.sqrt(np.sum((X_train_s - x_scaled) ** 2, axis=1))
nn_idx = np.argsort(dists)[:k]
nn_labels = y_train[nn_idx]
unique_lbls, counts = np.unique(nn_labels, return_counts=True)
order = np.argsort(-counts)
top_votes = [
    (str(classes[int(unique_lbls[i])]), float(counts[i] / k * 100.0), int(counts[i]))
    for i in order[:3]
]

with right_col:
    st.markdown("### 🎧 Prediction Result")
    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">Predicted Genre</div>
            <p class="result-genre">{classes[pred_idx]}</p>
            <span class="pill">k = {k}</span>
            <span class="pill">Euclidean</span>
            <span class="pill">Standardized</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Neighbor Vote Breakdown (Top Matches)")
    for genre_name, pct, vote_cnt in top_votes:
        st.write(f"**{genre_name}** — {vote_cnt}/{k} neighbors ({pct:.0f}%)")
        st.progress(min(max(pct / 100.0, 0.0), 1.0))

    st.markdown("#### Normalized Audio Profile")
    profile_vals = []
    for val, low, high in zip(inputs, lo, hi):
        norm = (val - low) / (high - low) if high > low else 0.5
        profile_vals.append(float(np.clip(norm, 0.0, 1.0)))
    profile_df = pd.DataFrame(
        {"Feature": [f.replace("_", " ").title() for f in features], "Level": profile_vals}
    ).set_index("Feature")
    st.bar_chart(profile_df, color="#1DB954", height=250)

st.markdown(
    """
    <div class="note-box">
        <strong>Limitations:</strong> Playlist/dataset genre labels can be noisy or overlapping,
        audio features alone miss lyrics and cultural context, and predictions are strictly for
        educational demonstration—not editorial or licensing decisions.
    </div>
    """,
    unsafe_allow_html=True,
)
