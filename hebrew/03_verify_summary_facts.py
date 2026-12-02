"""[Hebrew - Step 3] Verify Hebrew atomic facts against source conversation (Faithfulness)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import threading
from pathlib import Path
from typing import List, Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared.llm_client import LLMConfig, LocalLLMClient, log_error
from shared.pipeline_utils import extract_sample_index


class SummaryFactResult(BaseModel):
    fact_idx: int = Field(description="The fact index")
    conclusion: Literal["supported", "not supported"] = Field(
        description="Conclusion (supported or not supported)"
    )
    reason: str = Field(description="Concise explanation")


class SummaryFactResults(BaseModel):
    list_of_results: List[SummaryFactResult] = Field(description="List of results")


def run_step(
    benchmark_path: Path,
    input_dir: Path,
    output_dir: Path,
    prompt_path: Path,
    client: LocalLLMClient,
    batch_size: int = 10,
    models: list[str] | None = None,
) -> None:
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    prompt_template = prompt_path.read_text(encoding="utf-8")
    err_lock = threading.Lock()
    wanted = set(models) if models else None

    prompts: list[str] = []
    dest_paths: list[Path] = []

    for file in sorted(input_dir.rglob("sample*.json")):
        model_name = file.parent.name
        if wanted and model_name not in wanted:
            continue
        idx = extract_sample_index(file.name)
        dest_file = output_dir / model_name / f"sample{idx}_summary-facts-verification.json"
        if dest_file.exists():
            continue

        item = json.loads(file.read_text(encoding="utf-8"))
        prompt = (
            prompt_template
            + "\n[Conversation Context]\n"
            + benchmark[idx]["conversation"]
            + "\n[Conversation End]\n\n**Fact**\n"
        )
        for i, f in enumerate(item["atomic_facts"]):
            prompt += f"[{i}] {f}\n"

        prompts.append(prompt)
        dest_paths.append(dest_file)

    total = len(prompts)
    if total == 0:
        print("[Hebrew Step 3] Nothing to process (all outputs exist or no inputs found).")
        return

    print(f"[Hebrew Step 3] Verifying summary facts for {total} samples using {client.config.model}...")
    for i in range(0, total, batch_size):
        results = asyncio.run(
            client.ask_many(
                prompts[i : i + batch_size],
                output_model=SummaryFactResults,
                list_wrapper_key="list_of_results",
            )
        )
        for j, res in enumerate(results, start=i):
            dest_file = dest_paths[j]
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            try:
                if isinstance(res, BaseException):
                    raise res
                payload = [k.model_dump() for k in res.list_of_results]
                dest_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as exc:
                idx = extract_sample_index(dest_file.name)
                log_error(dest_file.parent / "error.jsonl", err_lock, idx, f"{type(exc).__name__}: {exc}")

        print(f"  Progress: {min(i + batch_size, total)}/{total}")


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Hebrew Step 3: Verify summary facts.")
    parser.add_argument(
        "--benchmark", type=Path, default=here / "data" / "OmniCSEval-Hebrew-kf.json"
    )
    parser.add_argument("--input-dir", type=Path, default=here / "outputs" / "atomic_facts")
    parser.add_argument(
        "--output-dir", type=Path, default=here / "outputs" / "summary_fact_verification"
    )
    parser.add_argument(
        "--prompt-path",
        type=Path,
        default=here / "prompts" / "summary_fact_verification_instruction.md",
    )
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--models", nargs="+", default=None)
    args = parser.parse_args()

    cfg = LLMConfig.from_env(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        concurrency=args.concurrency,
    )
    client = LocalLLMClient(cfg)
    run_step(
        args.benchmark,
        args.input_dir,
        args.output_dir,
        args.prompt_path,
        client,
        args.batch_size,
        args.models,
    )


if __name__ == "__main__":
    main()
