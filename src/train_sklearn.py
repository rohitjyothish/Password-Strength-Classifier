from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_WORDLIST_PATH, LABELS, MODEL_DIR
from .data import load_dataset, load_leaked_set, load_wordlist
from .features import PasswordFeatureExtractor
from .utils import save_json


def build_classifier(model_type: str):
    if model_type == "xgb":
        try:
            import xgboost as xgb

            return xgb.XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="multi:softprob",
                eval_metric="mlogloss",
                num_class=len(LABELS),
            )
        except Exception:
            print("xgboost not available. Falling back to RandomForest.")

    return RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )


def main():
    parser = argparse.ArgumentParser(description="Train sklearn password strength classifier")
    parser.add_argument("--data", type=Path, default=Path("data/sample_passwords.csv"))
    parser.add_argument("--model", choices=["rf", "xgb"], default="rf")
    parser.add_argument("--wordlist", type=Path, default=DEFAULT_WORDLIST_PATH)
    parser.add_argument("--leaked", type=Path, default=DEFAULT_WORDLIST_PATH)
    args = parser.parse_args()

    passwords, labels = load_dataset(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        passwords, labels, test_size=0.2, random_state=42, stratify=labels
    )

    wordlist = load_wordlist(args.wordlist)
    leaked_set = load_leaked_set(args.leaked)

    text_features = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=1)
    numeric_features = Pipeline(
        steps=[
            ("extract", PasswordFeatureExtractor(wordlist=wordlist, leaked_set=leaked_set)),
            ("scale", StandardScaler(with_mean=False)),
        ]
    )

    features = FeatureUnion(
        transformer_list=[
            ("text", text_features),
            ("numeric", numeric_features),
        ]
    )

    clf = build_classifier(args.model)

    pipeline = Pipeline(
        steps=[
            ("features", features),
            ("classifier", clf),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    report = classification_report(y_test, preds, target_names=LABELS, digits=4)
    print(report)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"sk_{args.model}.joblib"
    joblib.dump(pipeline, model_path)

    label_path = MODEL_DIR / "labels.json"
    save_json(label_path, {"labels": LABELS})

    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
