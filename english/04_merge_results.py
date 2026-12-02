"""[English - Step 4] Merge bundle, key-facts-matching, and summary-facts-verification per sample."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.pipeline_utils import merge_triplets


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="English Step 4: Merge triplet files into main_evaluation.")
    parser.add_argument("--atomic-dir", type=Path, default=here / "outputs" / "atomic_facts")
    parser.add_argument("--matching-dir", type=Path, default=here / "outputs" / "key_facts_matching")
    parser.add_argument(
        "--verification-dir", type=Path, default=here / "outputs" / "summary_fact_verification"
    )
    parser.add_argument("--output-dir", type=Path, default=here / "outputs" / "main_evaluation")
    parser.add_argument("--strict", action="store_true", help="Fail if any sample is missing a file.")
    args = parser.parse_args()

    stats = merge_triplets(
        args.atomic_dir,
        args.matching_dir,
        args.verification_dir,
        args.output_dir,
        strict=args.strict,
    )
    for model_name, s in stats.items():
        print(f"  {model_name}: merged={s['merged']}, incomplete={s['incomplete']}")
    print(f"[English Step 4] Merged outputs into {args.output_dir}")


if __name__ == "__main__":
    main()
