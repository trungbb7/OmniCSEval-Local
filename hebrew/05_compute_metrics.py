"""[Hebrew - Step 5] Compute Completeness, Conciseness, and Faithfulness metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.pipeline_utils import compute_metrics_for_workspace


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Hebrew Step 5: Compute quality metrics.")
    parser.add_argument(
        "--benchmark", type=Path, default=here / "data" / "OmniCSEval-Hebrew-kf.json"
    )
    parser.add_argument("--eval-dir", type=Path, default=here / "outputs" / "main_evaluation")
    parser.add_argument("--models", nargs="+", default=None, help="Optional model folder names.")
    args = parser.parse_args()

    compute_metrics_for_workspace(args.benchmark, args.eval_dir, models=args.models)


if __name__ == "__main__":
    main()
