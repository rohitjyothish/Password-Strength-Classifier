from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import joblib
import numpy as np
import tensorflow as tf

from .config import DEFAULT_WORDLIST_PATH, MODEL_DIR
from .data import load_leaked_set, load_wordlist
from .features import FeatureConfig, build_feature_matrix, compute_features, should_override
from .suggestions import build_suggestions
from .utils import load_json


def load_passwords_from_file(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def predict_dl(passwords: List[str], model_path: Path, wordlist: Path, leaked: Path):
    model = tf.keras.models.load_model(model_path)

    tokenizer_json = (MODEL_DIR / "tokenizer.json").read_text(encoding="utf-8")
    tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(tokenizer_json)

    meta = load_json(MODEL_DIR / "labels.json")
    labels = meta["labels"]
    max_len = meta.get("max_len", 32)

    def to_seq(items):
        seq = tokenizer.texts_to_sequences(items)
        return tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")

    wordlist_data = load_wordlist(wordlist)
    leaked_set = load_leaked_set(leaked)
    feature_cfg = FeatureConfig(wordlist=wordlist_data, leaked_set=leaked_set)

    X_seq = to_seq(passwords)
    X_feat = build_feature_matrix(passwords, feature_cfg)

    scaler = joblib.load(MODEL_DIR / "feature_scaler.pkl")
    X_feat = scaler.transform(X_feat)

    preds = model.predict({"seq": X_seq, "features": X_feat}, verbose=0)
    return labels, preds


def predict_sklearn(passwords: List[str], model_path: Path):
    pipeline = joblib.load(model_path)
    preds = pipeline.predict_proba(passwords)
    labels = load_json(MODEL_DIR / "labels.json")["labels"]
    return labels, preds


def main():
    parser = argparse.ArgumentParser(description="Predict password strength")
    parser.add_argument("--password", type=str)
    parser.add_argument("--file", type=Path)
    parser.add_argument("--model-type", choices=["dl", "sk"], default="dl")
    parser.add_argument("--model", type=Path, default=MODEL_DIR / "dl_bilstm.keras")
    parser.add_argument("--wordlist", type=Path, default=DEFAULT_WORDLIST_PATH)
    parser.add_argument("--leaked", type=Path, default=DEFAULT_WORDLIST_PATH)
    parser.add_argument("--suggest", action="store_true", help="Show suggestions for weak/medium passwords")
    args = parser.parse_args()

    if not args.password and not args.file:
        raise SystemExit("Provide --password or --file")

    passwords = [args.password] if args.password else load_passwords_from_file(args.file)

    wordlist_data = load_wordlist(args.wordlist)
    leaked_set = load_leaked_set(args.leaked)
    feature_cfg = FeatureConfig(wordlist=wordlist_data, leaked_set=leaked_set)

    if args.model_type == "dl":
        labels, preds = predict_dl(passwords, args.model, args.wordlist, args.leaked)
    else:
        labels, preds = predict_sklearn(passwords, args.model)

    for pwd, prob in zip(passwords, preds):
        features = compute_features(pwd, feature_cfg)
        if should_override(features):
            override_probs = np.zeros(len(labels), dtype=float)
            if "weak" in labels:
                override_probs[labels.index("weak")] = 1.0
            prob = override_probs
        idx = int(np.argmax(prob))
        label = labels[idx]
        prob_str = ", ".join([f"{labels[i]}={prob[i]:.3f}" for i in range(len(labels))])
        print(f"{pwd}\t{label}\t{prob_str}")

        if args.suggest and label in ("weak", "medium"):
            tips = build_suggestions(pwd, features)
            for tip in tips:
                print(f"  - {tip}")


if __name__ == "__main__":
    main()
