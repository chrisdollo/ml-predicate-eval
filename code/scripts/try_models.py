"""Try both sentiment models on your own sentences.

Run from code/:
    uv run python scripts/try_models.py "I love it" "Broke after two days"
    uv run python scripts/try_models.py            # interactive: type sentences, empty line to quit
    uv run python scripts/try_models.py --small-only "..."   # skip the large model (no 1.4 GB download)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `src` importable

from src.models import get_device, predict_large, predict_small


def show(texts: list[str], small_only: bool) -> None:
    labels, confs = predict_small(texts)
    large = predict_large(texts) if not small_only else [None] * len(texts)
    for text, label, conf, big in zip(texts, labels, confs, large):
        line = f"small: {label:<8} ({conf:.3f})"
        if big is not None:
            agree = "agree" if big == label else "DISAGREE"
            line += f" | large: {big:<8} | {agree}"
        print(f"{line} | {text[:60]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("texts", nargs="*")
    parser.add_argument("--small-only", action="store_true")
    args = parser.parse_args()
    print(f"device: {get_device()} (first run downloads the models)")

    if args.texts:
        show(args.texts, args.small_only)
        return
    while text := input("\ntext> ").strip():
        show([text], args.small_only)


if __name__ == "__main__":
    main()
