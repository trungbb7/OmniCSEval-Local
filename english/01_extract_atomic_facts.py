"""[English - Step 1] Decompose each summary into atomic_facts using a Local LLM."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.llm_client import LLMConfig, LocalLLMClient, log_error
from shared.pipeline_utils import extract_sample_index


class AtomicFacts(BaseModel):
    atomic_facts: List[str] = Field(description="List of atomic facts")


def run_step(
    input_dir: Path,
    output_dir: Path,
    prompt_path: Path,
    client: LocalLLMClient,
    batch_size: int = 10,
    models: list[str] | None = None,
) -> None:
    prompt_template = prompt_path.read_text(encoding="utf-8")
    err_lock = threading.Lock()
    wanted = set(models) if models else None

    prompts: list[str] = []
    items: list[dict] = []
    dest_paths: list[Path] = []

    for file in sorted(input_dir.rglob("sample*.json")):
        model_name = file.parent.name
        if wanted and model_name not in wanted:
            continue
        idx = extract_sample_index(file.name)
        dest_file = output_dir / model_name / f"sample{idx}_bundle.json"
        if dest_file.exists():
            continue

        item = json.loads(file.read_text(encoding="utf-8"))
        prompts.append(prompt_template.replace("<content>", item["summary"]))
        items.append(item)
        dest_paths.append(dest_file)

    total = len(prompts)
    if total == 0:
        print("[English Step 1] Nothing to process (all outputs exist or no inputs found).")
        return

    print(f"[English Step 1] Extracting atomic facts for {total} samples using {client.config.model}...")
    for i in range(0, total, batch_size):
        results = asyncio.run(
            client.ask_many(
                prompts[i : i + batch_size],
                output_model=AtomicFacts,
                list_wrapper_key="atomic_facts",
            )
        )
        for j, res in enumerate(results, start=i):
            dest_file = dest_paths[j]
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            try:
                if isinstance(res, BaseException):
                    raise res
                item = dict(items[j])
                item["atomic_facts"] = res.atomic_facts
                dest_file.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as exc:
                idx = extract_sample_index(dest_file.name)
                log_error(dest_file.parent / "error.jsonl", err_lock, idx, f"{type(exc).__name__}: {exc}")

        print(f"  Progress: {min(i + batch_size, total)}/{total}")


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="English Step 1: Extract atomic facts.")
    parser.add_argument("--input-dir", type=Path, default=here / "inputs")
    parser.add_argument("--output-dir", type=Path, default=here / "outputs" / "atomic_facts")
    parser.add_argument(
        "--prompt-path",
        type=Path,
        default=here / "prompts" / "summary_fact_decomposition_instruction.md",
    )
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--models", nargs="+", default=None, help="Filter specific input model folders.")
    args = parser.parse_args()

    cfg = LLMConfig.from_env(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        concurrency=args.concurrency,
    )
    client = LocalLLMClient(cfg)
    run_step(args.input_dir, args.output_dir, args.prompt_path, client, args.batch_size, args.models)


if __name__ == "__main__":
    main()
