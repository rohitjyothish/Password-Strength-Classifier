from __future__ import annotations

from typing import Dict, List


def build_suggestions(
    password: str,
    features: Dict[str, float],
    min_length: int = 12,
    similarity_threshold: float = 0.9,
) -> List[str]:
    suggestions: List[str] = []

    length = int(features.get("length", len(password)))
    if length < min_length:
        suggestions.append(f"Increase length to at least {min_length} characters.")

    if features.get("upper", 0.0) == 0:
        suggestions.append("Add at least one uppercase letter (A-Z).")
    if features.get("lower", 0.0) == 0:
        suggestions.append("Add at least one lowercase letter (a-z).")
    if features.get("digits", 0.0) == 0:
        suggestions.append("Add at least one digit (0-9).")
    if features.get("symbols", 0.0) == 0:
        suggestions.append("Add at least one symbol (e.g., !@#$).")

    if features.get("repeat_chars", 0.0) >= 2:
        suggestions.append("Avoid repeating characters.")

    if features.get("dict_similarity", 0.0) >= similarity_threshold:
        suggestions.append("Avoid common words or keyboard patterns.")

    if features.get("is_leaked", 0.0) >= 1.0:
        suggestions.append("Avoid known leaked passwords; create something unique.")

    if not suggestions:
        suggestions.append("Looks strong. Consider using a unique passphrase.")

    return suggestions
