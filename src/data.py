from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import LABELS
from .utils import safe_read_lines


def _normalize_label(value) -> int:
    if value is None:
        raise ValueError("Missing label value")
    if isinstance(value, str):
        val = value.strip().lower()
        if val in LABELS:
            return LABELS.index(val)
        if val.isdigit():
            value = int(val)
        else:
            raise ValueError(f"Unknown label string: {value}")
    if isinstance(value, (int, float)):
        idx = int(value)
        if idx in (0, 1, 2):
            return idx
        if idx in (1, 2, 3):
            return idx - 1
    raise ValueError(f"Unsupported label value: {value}")


def load_dataset(path: Path) -> Tuple[List[str], List[int]]:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    pwd_col = cols.get("password") or cols.get("pwd") or cols.get("pass")
    label_col = cols.get("strength") or cols.get("label") or cols.get("score")

    if pwd_col is None or label_col is None:
        raise ValueError(
            "CSV must contain columns for password and strength. "
            "Expected columns: password + strength/label/score."
        )

    passwords = df[pwd_col].astype(str).tolist()
    labels = [_normalize_label(v) for v in df[label_col].tolist()]

    return passwords, labels


def load_wordlist(path: Path) -> List[str]:
    return list(safe_read_lines(path))


def load_leaked_set(path: Path) -> set[str]:
    return set([line.lower() for line in safe_read_lines(path)])


def split_data(passwords: List[str], labels: List[int], test_size: float = 0.2, seed: int = 42):
    return train_test_split(
        passwords,
        labels,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )


def label_mapping() -> Dict[int, str]:
    return {i: name for i, name in enumerate(LABELS)}
