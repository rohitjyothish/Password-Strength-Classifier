from __future__ import annotations

from dataclasses import dataclass
try:
    from nltk.metrics.distance import jaro_winkler_similarity as _jw_similarity
except Exception:
    _jw_similarity = None
from difflib import SequenceMatcher
from typing import Dict, Iterable, List

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .utils import brute_force_bits, shannon_entropy_bits


@dataclass
class FeatureConfig:
    wordlist: List[str]
    leaked_set: set[str]


def _max_similarity(text: str, words: Iterable[str], max_candidates: int = 5000) -> float:
    if not text:
        return 0.0
    best = 0.0
    count = 0
    for word in words:
        if not word:
            continue
        count += 1
        if count > max_candidates:
            break
        if _jw_similarity is not None:
            ratio = _jw_similarity(text.lower(), word.lower())
        else:
            ratio = SequenceMatcher(None, text.lower(), word.lower()).ratio()
        if ratio > best:
            best = ratio
            if best >= 0.95:
                break
    return best


def compute_features(password: str, config: FeatureConfig) -> Dict[str, float]:
    length = len(password)
    lower = sum(1 for c in password if c.islower())
    upper = sum(1 for c in password if c.isupper())
    digits = sum(1 for c in password if c.isdigit())
    symbols = sum(1 for c in password if not c.isalnum())
    repeats = sum(1 for i in range(1, length) if password[i] == password[i - 1])

    entropy_bits = shannon_entropy_bits(password)
    brute_bits = brute_force_bits(password)
    similarity = _max_similarity(password, config.wordlist)
    is_leaked = 1.0 if password.lower() in config.leaked_set else 0.0

    return {
        "length": float(length),
        "lower": float(lower),
        "upper": float(upper),
        "digits": float(digits),
        "symbols": float(symbols),
        "repeat_chars": float(repeats),
        "entropy_bits": float(entropy_bits),
        "bruteforce_bits": float(brute_bits),
        "dict_similarity": float(similarity),
        "is_leaked": float(is_leaked),
    }


def should_override(features: Dict[str, float], similarity_threshold: float = 0.9) -> bool:
    is_leaked = features.get("is_leaked", 0.0) >= 1.0
    dict_match = features.get("dict_similarity", 0.0) >= similarity_threshold
    return is_leaked or dict_match


def feature_names() -> List[str]:
    sample = FeatureConfig(wordlist=[], leaked_set=set())
    return list(compute_features("", sample).keys())


def build_feature_matrix(passwords: Iterable[str], config: FeatureConfig) -> np.ndarray:
    rows = [compute_features(pwd, config) for pwd in passwords]
    cols = feature_names()
    matrix = np.array([[row[col] for col in cols] for row in rows], dtype=np.float32)
    return matrix


class PasswordFeatureExtractor(BaseEstimator, TransformerMixin):
    def __init__(self, wordlist: List[str] | None = None, leaked_set: set[str] | None = None):
        self.wordlist = wordlist or []
        self.leaked_set = leaked_set or set()
        self._config = FeatureConfig(self.wordlist, self.leaked_set)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return build_feature_matrix(X, self._config)
