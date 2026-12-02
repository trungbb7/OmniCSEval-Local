"""[English - Step 0 (Optional)] Clean summaries and split into `summ_sents`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.pipeline_utils import prepare_bundle_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare English summary bundles (split summ_sents).")
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent / "inputs")
    parser.add_argument("--force", action="store_true", help="Re-split even if summ_sents already exists.")
    args = parser.parse_args()

    updated = prepare_bundle_inputs(args.input_dir, language="en", force_resplit=args.force)
    print(f"[English Step 0] Prepared/updated {updated} bundle files in {args.input_dir}")


if __name__ == "__main__":
    main()
