#!/usr/bin/env python3
"""Run the complete Hebrew OmniCSEval pipeline end-to-end."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(script: Path, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(script), *extra_args]
    print(f"\n=== Running {script.name} ===")
    subprocess.run(cmd, check=True)


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run full Hebrew OmniCSEval pipeline.")
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--source", type=Path, default=None, help="Optional custom Hebrew summaries JSON.")
    parser.add_argument("--benchmark", type=Path, default=None, help="Optional custom Hebrew-kf benchmark JSON.")
    parser.add_argument("--limit", type=int, default=None, help="Only extract key_facts for first N samples in Step 0.")
    parser.add_argument(
        "--skip-key-facts",
        action="store_true",
        help="Skip Step 0 if OmniCSEval-Hebrew-kf.json already exists.",
    )
    parser.add_argument("--skip-prepare", action="store_true")
    args = parser.parse_args()

    base_llm_args: list[str] = ["--batch-size", str(args.batch_size)]
    if args.base_url:
        base_llm_args += ["--base-url", args.base_url]
    if args.api_key:
        base_llm_args += ["--api-key", args.api_key]
    if args.model:
        base_llm_args += ["--model", args.model]
    if args.concurrency is not None:
        base_llm_args += ["--concurrency", str(args.concurrency)]

    model_llm_args = list(base_llm_args)
    if args.models:
        model_llm_args += ["--models", *args.models]

    bench_args = ["--benchmark", str(args.benchmark)] if args.benchmark else []

    if not args.skip_key_facts:
        step0_args = list(base_llm_args)
        if args.limit is not None:
            step0_args += ["--limit", str(args.limit)]
        if args.source:
            step0_args += ["--source", str(args.source)]
        if args.benchmark:
            step0_args += ["--out-benchmark", str(args.benchmark)]
        run(here / "00_extract_key_facts.py", step0_args)
    if not args.skip_prepare:
        run(here / "00b_prepare_inputs.py", [])
    run(here / "01_extract_atomic_facts.py", model_llm_args)
    run(here / "02_extract_key_facts_matching.py", model_llm_args + bench_args)
    run(here / "03_verify_summary_facts.py", model_llm_args + bench_args)
    run(here / "04_merge_results.py", [])
    run(here / "05_compute_metrics.py", (["--models", *args.models] if args.models else []) + bench_args)


if __name__ == "__main__":
    main()
