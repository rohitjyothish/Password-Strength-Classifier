from __future__ import annotations

import argparse
import csv
from pathlib import Path


def normalize_strength(value: str) -> str | None:
    v = value.strip().lower()
    if v in {"weak", "medium", "strong"}:
        return v
    if v.isdigit():
        # Common datasets use 0/1/2 or 1/2/3
        num = int(v)
        if num in (0, 1, 2):
            return str(num)
        if num in (1, 2, 3):
            return str(num - 1)
    return None


def main():
    parser = argparse.ArgumentParser(description="Clean password strength CSV with commas in passwords")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    kept = 0

    with args.input.open("r", encoding="utf-8", errors="ignore") as src, \
            args.output.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["password", "strength"])
        header = next(src, None)
        if header is None:
            raise SystemExit("Empty input file")

        for line in src:
            total += 1
            line = line.rstrip("\n\r")
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 2:
                continue
            strength_raw = parts[-1]
            strength = normalize_strength(strength_raw)
            if strength is None:
                continue
            password = ",".join(parts[:-1]).strip()
            if not password:
                continue
            writer.writerow([password, strength])
            kept += 1

    print(f"Input rows: {total}")
    print(f"Kept rows: {kept}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
