"""[Hebrew - Step 0] Extract key_facts from OmniCSEval-Hebrew_summaries.json using 2-turn
extraction + self-reflection on a Local LLM, and build OmniCSEval-Hebrew-kf.json."""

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


class KeyFactsOutput(BaseModel):
    key_facts: List[str] = Field(default_factory=list, description="List of key facts")


class NonKeyFact(BaseModel):
    non_key_fact: str = Field(description="Original fact content, copied verbatim")
    reason: str = Field(description="Concise explanation")


class ReflectionOutput(BaseModel):
    non_key_facts: List[NonKeyFact] = Field(
        default_factory=list,
        description="Facts from the previous turn that are not key facts",
    )


REFLECTION_SUFFIX = (
    '\n\nReturn a JSON object with a single key "non_key_facts": '
    '{"non_key_facts": [{"non_key_fact": "...", "reason": "..."}]}. '
    'If all facts are still key, return {"non_key_facts": []}.'
)


async def extract_one(
    client: LocalLLMClient,
    extract_prompt: str,
    reflection_prompt: str,
    system_prompt: str,
) -> dict:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": extract_prompt},
    ]
    step1, raw1 = await client.chat(
        messages, output_model=KeyFactsOutput, list_wrapper_key="key_facts"
    )
    messages.append({"role": "assistant", "content": raw1})
    messages.append({"role": "user", "content": reflection_prompt})

    step2, _ = await client.chat(
        messages, output_model=ReflectionOutput, list_wrapper_key="non_key_facts"
    )

    removed = {x.non_key_fact.strip() for x in step2.non_key_facts}
    refined = [f for f in step1.key_facts if f.strip() not in removed]
    return {
        "key_facts": refined,
        "original_key_facts": step1.key_facts,
        "non_key_facts": [x.model_dump() for x in step2.non_key_facts],
    }


async def run_batch(
    client: LocalLLMClient,
    jobs: list[str],
    reflection_prompt: str,
    system_prompt: str,
) -> list:
    sem = asyncio.Semaphore(client.config.concurrency)

    async def one(p: str):
        async with sem:
            return await extract_one(client, p, reflection_prompt, system_prompt)

    return await asyncio.gather(*(one(p) for p in jobs), return_exceptions=True)


def build_kf_benchmark(source_path: Path, kf_dir: Path, out_benchmark: Path) -> int:
    data = json.loads(source_path.read_text(encoding="utf-8"))
    filled = 0
    for i, item in enumerate(data):
        kf_file = kf_dir / f"sample{i}.json"
        if kf_file.is_file():
            kf_data = json.loads(kf_file.read_text(encoding="utf-8"))
            item["key_facts"] = kf_data.get("key_facts", [])
            filled += 1
    out_benchmark.parent.mkdir(parents=True, exist_ok=True)
    out_benchmark.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return filled


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Hebrew Step 0: Extract key_facts with self-reflection.")
    parser.add_argument(
        "--source", type=Path, default=here / "data" / "OmniCSEval-Hebrew_summaries.json"
    )
    parser.add_argument("--kf-dir", type=Path, default=here / "outputs" / "key_facts")
    parser.add_argument(
        "--out-benchmark", type=Path, default=here / "data" / "OmniCSEval-Hebrew-kf.json"
    )
    parser.add_argument(
        "--extract-prompt",
        type=Path,
        default=here / "prompts" / "key_fact_extraction_instruction.md",
    )
    parser.add_argument(
        "--reflection-prompt",
        type=Path,
        default=here / "prompts" / "self_reflection_instruction.md",
    )
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None, help="Only extract first N samples (useful for quick tests).")
    args = parser.parse_args()

    args.kf_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.source.read_text(encoding="utf-8"))
    target_data = data[: args.limit] if args.limit is not None else data
    extract_template = args.extract_prompt.read_text(encoding="utf-8")
    reflection_prompt = args.reflection_prompt.read_text(encoding="utf-8") + REFLECTION_SUFFIX
    system_prompt = "You are a helpful assistant."

    jobs: list[str] = []
    indices: list[int] = []
    for i, item in enumerate(target_data):
        out_file = args.kf_dir / f"sample{i}.json"
        if out_file.exists():
            continue
        jobs.append(extract_template.replace("<content>", item["conversation"]))
        indices.append(i)

    cfg = LLMConfig.from_env(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        concurrency=args.concurrency,
    )
    client = LocalLLMClient(cfg)
    err_lock = threading.Lock()

    total = len(jobs)
    if total == 0:
        print("[Hebrew Step 0] All key_facts already extracted.")
    else:
        print(f"[Hebrew Step 0] Extracting key_facts for {total} samples using {cfg.model}...")
        for i in range(0, total, args.batch_size):
            results = asyncio.run(
                run_batch(client, jobs[i : i + args.batch_size], reflection_prompt, system_prompt)
            )
            for j, res in enumerate(results, start=i):
                sample_idx = indices[j]
                out_file = args.kf_dir / f"sample{sample_idx}.json"
                try:
                    if isinstance(res, BaseException):
                        raise res
                    out_file.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception as exc:
                    log_error(
                        args.kf_dir / "error.jsonl",
                        err_lock,
                        sample_idx,
                        f"{type(exc).__name__}: {exc}",
                    )
            print(f"  Progress: {min(i + args.batch_size, total)}/{total}")

    filled = build_kf_benchmark(args.source, args.kf_dir, args.out_benchmark)
    print(f"[Hebrew Step 0] Built {args.out_benchmark} ({filled}/{len(data)} samples have key_facts).")


if __name__ == "__main__":
    main()
