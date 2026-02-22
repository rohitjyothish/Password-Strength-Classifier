from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping

from .config import DEFAULT_MAX_LEN, DEFAULT_WORDLIST_PATH, LABELS, MODEL_DIR
from .data import load_dataset, load_leaked_set, load_wordlist, split_data
from .features import FeatureConfig, build_feature_matrix
from .utils import load_json, save_json, set_seed


def build_model(model_type: str, vocab_size: int, max_len: int, n_features: int, num_classes: int):
    seq_input = tf.keras.Input(shape=(max_len,), name="seq")
    feat_input = tf.keras.Input(shape=(n_features,), name="features")

    x = tf.keras.layers.Embedding(vocab_size, 64, mask_zero=True)(seq_input)

    if model_type == "cnn":
        x = tf.keras.layers.Conv1D(128, 5, activation="relu")(x)
        x = tf.keras.layers.GlobalMaxPooling1D()(x)
    elif model_type == "bilstm":
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64))(x)
    else:
        x = tf.keras.layers.LSTM(64)(x)

    x = tf.keras.layers.Concatenate()([x, feat_input])
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    output = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=[seq_input, feat_input], outputs=output)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description="Train DL password strength classifier")
    parser.add_argument("--data", type=Path, default=Path("data/sample_passwords.csv"))
    parser.add_argument("--model", choices=["lstm", "bilstm", "cnn"], default="bilstm")
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--wordlist", type=Path, default=DEFAULT_WORDLIST_PATH)
    parser.add_argument("--leaked", type=Path, default=DEFAULT_WORDLIST_PATH)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    passwords, labels = load_dataset(args.data)
    train_pwds, test_pwds, train_labels, test_labels = split_data(passwords, labels, seed=args.seed)
    train_pwds, val_pwds, train_labels, val_labels = train_test_split(
        train_pwds, train_labels, test_size=0.2, random_state=args.seed, stratify=train_labels
    )

    tokenizer = tf.keras.preprocessing.text.Tokenizer(char_level=True, lower=False, filters=None)
    tokenizer.fit_on_texts(train_pwds)
    max_len = min(args.max_len, max(len(p) for p in passwords))

    def to_seq(items):
        seq = tokenizer.texts_to_sequences(items)
        return tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")

    X_train_seq = to_seq(train_pwds)
    X_val_seq = to_seq(val_pwds)
    X_test_seq = to_seq(test_pwds)

    wordlist = load_wordlist(args.wordlist)
    leaked_set = load_leaked_set(args.leaked)
    feature_cfg = FeatureConfig(wordlist=wordlist, leaked_set=leaked_set)

    X_train_feat = build_feature_matrix(train_pwds, feature_cfg)
    X_val_feat = build_feature_matrix(val_pwds, feature_cfg)
    X_test_feat = build_feature_matrix(test_pwds, feature_cfg)

    scaler = StandardScaler()
    X_train_feat = scaler.fit_transform(X_train_feat)
    X_val_feat = scaler.transform(X_val_feat)
    X_test_feat = scaler.transform(X_test_feat)

    model = build_model(
        model_type=args.model,
        vocab_size=len(tokenizer.word_index) + 1,
        max_len=max_len,
        n_features=X_train_feat.shape[1],
        num_classes=len(LABELS),
    )

    callbacks = [EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)]
    model.fit(
        {"seq": X_train_seq, "features": X_train_feat},
        np.array(train_labels),
        validation_data=({"seq": X_val_seq, "features": X_val_feat}, np.array(val_labels)),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    preds = model.predict({"seq": X_test_seq, "features": X_test_feat}, verbose=0)
    pred_labels = preds.argmax(axis=1)
    report = classification_report(test_labels, pred_labels, target_names=LABELS, digits=4)
    print(report)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"dl_{args.model}.keras"
    model.save(model_path)

    tokenizer_path = MODEL_DIR / "tokenizer.json"
    tokenizer_json = tokenizer.to_json()
    tokenizer_path.write_text(tokenizer_json, encoding="utf-8")

    scaler_path = MODEL_DIR / "feature_scaler.pkl"
    joblib.dump(scaler, scaler_path)

    label_path = MODEL_DIR / "labels.json"
    save_json(label_path, {"labels": LABELS, "max_len": max_len, "model": args.model})

    print(f"Saved model to {model_path}")


if __name__ == "__main__":
    main()
