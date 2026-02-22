from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf

from src.config import DEFAULT_WORDLIST_PATH, MODEL_DIR
from src.data import load_leaked_set, load_wordlist
from src.features import FeatureConfig, compute_features, build_feature_matrix, should_override
from src.suggestions import build_suggestions
from src.utils import load_json


@st.cache_resource
def load_dl_model(model_path: Path):
    model = tf.keras.models.load_model(model_path)
    tokenizer_json = (MODEL_DIR / "tokenizer.json").read_text(encoding="utf-8")
    tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(tokenizer_json)
    meta = load_json(MODEL_DIR / "labels.json")
    scaler = joblib.load(MODEL_DIR / "feature_scaler.pkl")
    return model, tokenizer, meta, scaler


@st.cache_resource
def load_sklearn_model(model_path: Path):
    pipeline = joblib.load(model_path)
    meta = load_json(MODEL_DIR / "labels.json")
    return pipeline, meta


def run_dl(model_path: Path, password: str, wordlist_path: Path, leaked_path: Path):
    model, tokenizer, meta, scaler = load_dl_model(model_path)
    labels = meta["labels"]
    max_len = meta.get("max_len", 32)

    seq = tokenizer.texts_to_sequences([password])
    seq = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")

    wordlist = load_wordlist(wordlist_path)
    leaked = load_leaked_set(leaked_path)
    cfg = FeatureConfig(wordlist=wordlist, leaked_set=leaked)
    feat = build_feature_matrix([password], cfg)
    feat = scaler.transform(feat)

    probs = model.predict({"seq": seq, "features": feat}, verbose=0)[0]
    return labels, probs


def run_sklearn(model_path: Path, password: str):
    pipeline, meta = load_sklearn_model(model_path)
    labels = meta["labels"]
    probs = pipeline.predict_proba([password])[0]
    return labels, probs


def main():
    st.set_page_config(page_title="Password Strength Classifier", layout="centered")
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Source+Code+Pro:wght@500&display=swap');
        :root {
            --ink: #0f172a;
            --muted: #475569;
            --panel: rgba(255, 255, 255, 0.9);
            --stroke: #e2e8f0;
            --shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
            --weak: #ef4444;
            --medium: #f59e0b;
            --strong: #22c55e;
        }
        html, body, [class*="css"] {
            font-family: 'Space Grotesk', sans-serif;
            color: var(--ink);
        }
        .stApp {
            background: radial-gradient(circle at top left, #e0f2fe 0%, #f8fafc 45%, #ecfeff 100%);
        }
        .hero {
            padding: 24px 28px;
            border: 1px solid var(--stroke);
            border-radius: 20px;
            background: var(--panel);
            box-shadow: var(--shadow);
        }
        .hero h1 {
            margin: 0;
            font-size: 2.1rem;
            letter-spacing: -0.02em;
        }
        .hero p {
            margin: 8px 0 0 0;
            color: var(--muted);
            font-size: 1rem;
        }
        .card {
            padding: 18px 20px;
            border: 1px solid var(--stroke);
            border-radius: 16px;
            background: var(--panel);
            box-shadow: var(--shadow);
        }
        .badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 12px;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.9rem;
        }
        .badge.weak { background: rgba(239, 68, 68, 0.15); color: #991b1b; }
        .badge.medium { background: rgba(245, 158, 11, 0.18); color: #92400e; }
        .badge.strong { background: rgba(34, 197, 94, 0.18); color: #166534; }
        .prob-row {
            display: grid;
            grid-template-columns: 110px 1fr 60px;
            gap: 12px;
            align-items: center;
            margin-bottom: 10px;
            font-size: 0.95rem;
        }
        .prob-track {
            width: 100%;
            height: 10px;
            border-radius: 999px;
            background: #e2e8f0;
            overflow: hidden;
        }
        .prob-fill {
            height: 100%;
            border-radius: 999px;
        }
        .prob-fill.weak { background: var(--weak); }
        .prob-fill.medium { background: var(--medium); }
        .prob-fill.strong { background: var(--strong); }
        .mono {
            font-family: 'Source Code Pro', monospace;
        }
        .hint {
            color: var(--muted);
            font-size: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <h1>Password Strength Classifier</h1>
            <p>Character-level ML + security features to label passwords as weak, medium, or strong.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    available_models = list(MODEL_DIR.glob("dl_*.keras")) + list(MODEL_DIR.glob("sk_*.joblib"))
    if not available_models:
        st.warning("No trained models found in ./models. Train a model first.")
        st.code("python -m src.train_dl --data data/sample_passwords.csv --model bilstm", language="bash")
        return

    st.write("")
    st.subheader("Inputs")
    left, right = st.columns([2, 1])
    with left:
        password = st.text_input("Password", type="password", placeholder="Enter a password to analyze")
        st.markdown('<div class="hint"></div>', unsafe_allow_html=True)
    with right:
        model_names = sorted([m.name for m in available_models], key=lambda x: (0 if x.startswith("dl_") else 1, x))
        model_choice = st.selectbox("Model", model_names)
        model_path = MODEL_DIR / model_choice
        st.markdown('<div class="hint"></div>', unsafe_allow_html=True)

    wordlist_path = Path(DEFAULT_WORDLIST_PATH)
    leaked_path = Path(DEFAULT_WORDLIST_PATH)

    st.write("")
    if st.button("Analyze", type="primary", use_container_width=True):
        if not password:
            st.error("Enter a password to analyze.")
            return

        if model_path.suffix == ".keras":
            labels, probs = run_dl(model_path, password, wordlist_path, leaked_path)
        else:
            labels, probs = run_sklearn(model_path, password)

        wordlist = load_wordlist(wordlist_path)
        leaked = load_leaked_set(leaked_path)
        cfg = FeatureConfig(wordlist=wordlist, leaked_set=leaked)
        feats = compute_features(password, cfg)

        if should_override(feats):
            override_probs = np.zeros(len(labels), dtype=float)
            if "weak" in labels:
                override_probs[labels.index("weak")] = 1.0
            probs = override_probs
            st.info("Override applied: password matched leaked/dictionary list.")

        pred_idx = int(np.argmax(probs))
        pred_label = labels[pred_idx]

        st.write("")
        st.subheader("Results")
        left_col, right_col = st.columns([2, 1])

        with left_col:
            strength_class = pred_label.lower()
            st.markdown(
                f"""
                <div class="card">
                    <div class="mono hint">Prediction</div>
                    <div style="margin-top:10px;">
                        <span class="badge {strength_class}">{pred_label.upper()}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.write("")
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="mono hint">Probabilities</div>', unsafe_allow_html=True)
            for label, prob in zip(labels, probs):
                label_class = label.lower()
                pct = int(round(prob * 100))
                st.markdown(
                    f"""
                    <div class="prob-row">
                        <div>{label.title()}</div>
                        <div class="prob-track"><div class="prob-fill {label_class}" style="width:{pct}%;"></div></div>
                        <div class="mono">{pct}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        with right_col:
            if pred_label in ("weak", "medium"):
                suggestions = build_suggestions(password, feats)
                st.markdown(
                    "<div class='card'><div class='mono hint'>Suggestions</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "<ul>" + "".join([f"<li>{item}</li>" for item in suggestions]) + "</ul>",
                    unsafe_allow_html=True,
                )
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.markdown(
                    "<div class='card'><div class='mono hint'>Suggestions</div>"
                    "<p>Looks strong. Consider using a unique passphrase you have never used before.</p></div>",
                    unsafe_allow_html=True,
                )

        with st.expander("Feature Snapshot"):
            st.json(feats)


if __name__ == "__main__":
    main()
