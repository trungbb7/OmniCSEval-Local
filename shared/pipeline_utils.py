"""Shared pipeline utilities: sample discovery, sentence splitting, merging, and metrics."""

from __future__ import annotations

import json
import math
import re
import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

SAMPLE_INDEX_RE = re.compile(r"^sample(\d+)(?:_.*)?\.json$")
SUPPORTED = "supported"
NOT_SUPPORTED = "not supported"
ALLOWED_CONCLUSIONS = {SUPPORTED, NOT_SUPPORTED}


def extract_sample_index(filename: str) -> int:
    m = SAMPLE_INDEX_RE.match(filename)
    if not m:
        raise ValueError(f"Cannot parse sample index from filename: {filename!r}")
    return int(m.group(1))


def clean_summary_text(summary: str) -> str:
    """Normalize punctuation artifacts before sentence segmentation."""
    summary = summary.replace("...", "<<<ELLIPSIS>>>")
    summary = summary.replace("..", ".")
    summary = summary.replace(". .", ".")
    summary = summary.replace("~~~", "")
    summary = summary.replace("<<<ELLIPSIS>>>", "...")
    summary = summary.replace("\n.", "")
    summary = summary.replace("?.", "?")
    summary = summary.replace("!.", "!")
    return summary.strip()


def split_sentences(text: str, language: str = "en") -> list[str]:
    """Split summary into sentences. Uses pysbd if installed, otherwise regex fallback."""
    cleaned = clean_summary_text(text)
    if not cleaned:
        return []
    if language == "en":
        try:
            import pysbd  # type: ignore

            seg = pysbd.Segmenter(language="en", clean=False)
            sents = [s.strip() for s in seg.segment(cleaned) if s.strip()]
            if sents:
                return sents
        except ImportError:
            pass
    # Fallback / Hebrew sentence splitter
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if s.strip()]
    return sents or [cleaned]


def prepare_bundle_inputs(
    input_dir: Path,
    language: str = "en",
    force_resplit: bool = False,
) -> int:
    """Ensure every sample*_bundle.json (or sample*.json) in input_dir/<model>/ has summ_sents."""
    updated = 0
    for file in sorted(input_dir.rglob("sample*.json")):
        with file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "summary" not in data:
            continue
        if force_resplit or not data.get("summ_sents"):
            data["summary"] = clean_summary_text(data["summary"])
            data["summ_sents"] = split_sentences(data["summary"], language=language)
            with file.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            updated += 1
    return updated


def merge_triplets(
    atomic_dir: Path,
    matching_dir: Path,
    verification_dir: Path,
    output_dir: Path,
    strict: bool = False,
) -> dict[str, dict[str, int]]:
    """Combine sample{i}_bundle, sample{i}_key-facts-matching, and
    sample{i}_summary-facts-verification into output_dir/<model>/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_stats: dict[str, dict[str, int]] = {}

    model_dirs = sorted([d for d in atomic_dir.iterdir() if d.is_dir()], key=lambda p: p.name)
    for model_dir in model_dirs:
        model_name = model_dir.name
        dest_model_dir = output_dir / model_name
        dest_model_dir.mkdir(parents=True, exist_ok=True)

        copied = 0
        incomplete = 0
        for bundle_file in sorted(model_dir.glob("sample*.json")):
            idx = extract_sample_index(bundle_file.name)
            bundle_name = f"sample{idx}_bundle.json"
            matching_file = matching_dir / model_name / f"sample{idx}_key-facts-matching.json"
            verif_file = (
                verification_dir / model_name / f"sample{idx}_summary-facts-verification.json"
            )

            missing = [
                p for p in (bundle_file, matching_file, verif_file) if not p.is_file()
            ]
            if missing:
                incomplete += 1
                if strict:
                    raise FileNotFoundError(
                        f"[{model_name}] sample{idx} missing: {[str(m) for m in missing]}"
                    )
                continue

            shutil.copy2(bundle_file, dest_model_dir / bundle_name)
            shutil.copy2(matching_file, dest_model_dir / matching_file.name)
            shutil.copy2(verif_file, dest_model_dir / verif_file.name)
            copied += 1

        summary_stats[model_name] = {"merged": copied, "incomplete": incomplete}
    return summary_stats


# --------------------------------------------------------------------------- #
# Metrics computation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SampleMetrics:
    completeness: float
    conciseness: float
    faithfulness: float
    reasoning_tokens: int | None


@dataclass(frozen=True)
class AggregateMetrics:
    completeness: float
    conciseness: float
    faithfulness: float
    reasoning_tokens: float | None


def _require_numeric_alignment(path: Path, item: dict[str, Any], pos: int) -> int | None:
    value = item.get("align_sentence_idx")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{path}[{pos}].align_sentence_idx must be int or null, got {value!r}"
        )
    return value


def compute_sample_metrics(eval_dir: Path, index: int) -> SampleMetrics:
    bundle_path = eval_dir / f"sample{index}_bundle.json"
    matching_path = eval_dir / f"sample{index}_key-facts-matching.json"
    verif_path = eval_dir / f"sample{index}_summary-facts-verification.json"

    for p in (bundle_path, matching_path, verif_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    key_matching = json.loads(matching_path.read_text(encoding="utf-8"))
    verification = json.loads(verif_path.read_text(encoding="utf-8"))

    summ_sents = bundle.get("summ_sents")
    if not isinstance(summ_sents, list) or not summ_sents:
        raise ValueError(f"{bundle_path}.summ_sents must be a non-empty list")
    if not isinstance(key_matching, list) or not key_matching:
        raise ValueError(f"{matching_path} must be a non-empty list")
    if not isinstance(verification, list) or not verification:
        raise ValueError(f"{verif_path} must be a non-empty list")

    reasoning_tokens = bundle.get("reasoning_tokens")

    aligned_key_facts = 0
    aligned_sentence_indices: set[int] = set()
    for pos, item in enumerate(key_matching):
        align_idx = _require_numeric_alignment(matching_path, item, pos)
        if align_idx is None:
            continue
        if align_idx < 0 or align_idx >= len(summ_sents):
            raise ValueError(
                f"{matching_path}[{pos}].align_sentence_idx={align_idx} out of range "
                f"for {len(summ_sents)} sentences"
            )
        aligned_key_facts += 1
        aligned_sentence_indices.add(align_idx)

    supported_facts = 0
    for pos, item in enumerate(verification):
        conclusion = item.get("conclusion")
        if conclusion not in ALLOWED_CONCLUSIONS:
            raise ValueError(
                f"{verif_path}[{pos}].conclusion must be supported/not supported, got {conclusion!r}"
            )
        if conclusion == SUPPORTED:
            supported_facts += 1

    return SampleMetrics(
        completeness=aligned_key_facts / len(key_matching),
        conciseness=len(aligned_sentence_indices) / len(summ_sents),
        faithfulness=supported_facts / len(verification),
        reasoning_tokens=reasoning_tokens,
    )


def aggregate(metrics: Iterable[SampleMetrics]) -> AggregateMetrics:
    items = list(metrics)
    if not items:
        raise ValueError("Cannot aggregate empty metrics list")
    tokens = [m.reasoning_tokens for m in items if m.reasoning_tokens is not None]
    return AggregateMetrics(
        completeness=statistics.fmean(m.completeness for m in items),
        conciseness=statistics.fmean(m.conciseness for m in items),
        faithfulness=statistics.fmean(m.faithfulness for m in items),
        reasoning_tokens=statistics.fmean(tokens) if len(tokens) == len(items) else None,
    )


def _fmt_pct(v: float) -> str:
    return "nan" if not math.isfinite(v) else f"{v * 100:.1f}"


def _fmt_pct_std(v: float) -> str:
    return "nan" if not math.isfinite(v) else f"{v * 100:.2f}"


def render_table(
    model_name: str,
    scenario_order: list[str],
    scenario_aggs: dict[str, AggregateMetrics],
    overall: AggregateMetrics,
    std: AggregateMetrics | None,
) -> str:
    headers = ["Scenario", "Completeness", "Conciseness", "Faithfulness"]
    rows: list[list[str]] = []
    for sc in scenario_order:
        agg = scenario_aggs[sc]
        rows.append([sc, _fmt_pct(agg.completeness), _fmt_pct(agg.conciseness), _fmt_pct(agg.faithfulness)])
    rows.append(
        [
            "Overall",
            _fmt_pct(overall.completeness),
            _fmt_pct(overall.conciseness),
            _fmt_pct(overall.faithfulness),
        ]
    )
    if std is not None:
        rows.append(
            [
                "Scenario-Std",
                _fmt_pct_std(std.completeness),
                _fmt_pct_std(std.conciseness),
                _fmt_pct_std(std.faithfulness),
            ]
        )

    widths = [max(len(headers[c]), *(len(r[c]) for r in rows)) for c in range(len(headers))]

    def line(l: str, m: str, r: str) -> str:
        return l + m.join("─" * (w + 2) for w in widths) + r

    def fmt_row(vals: list[str]) -> str:
        return "│ " + " │ ".join(
            vals[c].ljust(widths[c]) if c == 0 else vals[c].rjust(widths[c])
            for c in range(len(vals))
        ) + " │"

    out = [model_name, line("┌", "┬", "┐"), fmt_row(headers), line("├", "┼", "┤")]
    for idx, r in enumerate(rows):
        if idx == len(scenario_order):
            out.append(line("├", "┼", "┤"))
        out.append(fmt_row(r))
    out.append(line("└", "┴", "┘"))
    return "\n".join(out)


def compute_metrics_for_workspace(
    benchmark_path: Path,
    eval_root: Path,
    models: list[str] | None = None,
) -> None:
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    by_scenario: dict[str, list[int]] = {}
    scenario_order: list[str] = []
    for idx, sample in enumerate(benchmark):
        sc = sample.get("scenario", "Default")
        if sc not in by_scenario:
            by_scenario[sc] = []
            scenario_order.append(sc)
        by_scenario[sc].append(idx)

    dirs = sorted([d for d in eval_root.iterdir() if d.is_dir()], key=lambda p: p.name)
    if models:
        wanted = set(models)
        dirs = [d for d in dirs if d.name in wanted]
    if not dirs:
        raise ValueError(f"No evaluation directories found in {eval_root}")

    for eval_dir in dirs:
        # Compute for all samples present in eval_dir (or all benchmark samples)
        present_indices = [
            idx
            for idx in range(len(benchmark))
            if (eval_dir / f"sample{idx}_bundle.json").is_file()
            and (eval_dir / f"sample{idx}_key-facts-matching.json").is_file()
            and (eval_dir / f"sample{idx}_summary-facts-verification.json").is_file()
        ]
        if not present_indices:
            print(f"[SKIP] {eval_dir.name}: no complete sample triplets found.")
            continue

        sample_metrics: dict[int, SampleMetrics] = {}
        for idx in present_indices:
            sample_metrics[idx] = compute_sample_metrics(eval_dir, idx)

        active_scenarios = []
        scenario_aggs: dict[str, AggregateMetrics] = {}
        for sc in scenario_order:
            sc_indices = [i for i in by_scenario[sc] if i in sample_metrics]
            if sc_indices:
                active_scenarios.append(sc)
                scenario_aggs[sc] = aggregate(sample_metrics[i] for i in sc_indices)

        overall = aggregate(sample_metrics.values())
        std = None
        if len(active_scenarios) > 1:
            aggs = [scenario_aggs[sc] for sc in active_scenarios]
            std = AggregateMetrics(
                completeness=statistics.pstdev(a.completeness for a in aggs),
                conciseness=statistics.pstdev(a.conciseness for a in aggs),
                faithfulness=statistics.pstdev(a.faithfulness for a in aggs),
                reasoning_tokens=None,
            )

        print(render_table(eval_dir.name, active_scenarios, scenario_aggs, overall, std))
        print(f"Samples evaluated: {len(present_indices)}/{len(benchmark)}\n")
