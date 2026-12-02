"""Split `summary` into sentences and replace `summ_sents` in bundle JSON file(s)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# Match sentence-ending punctuation (. ! ? or ellipsis …) optionally followed
# by a closing quote/bracket, then whitespace (fixed-width lookbehinds for stdlib re).
_SENT_SPLIT_RE = re.compile(
    r'(?:(?<=[.!?…])|(?<=[.!?…]["\'\u05f4\u201d\u2019\)\]]))\s+|\n+'
)


def clean_summary_text(summary: str) -> str:
    """Normalize common punctuation artifacts without altering sentence content."""
    text = summary.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("...", "<<<ELLIPSIS>>>")
    text = text.replace("..", ".").replace(". .", ".")
    text = text.replace("?.", "?").replace("!.", "!")
    text = text.replace("<<<ELLIPSIS>>>", "...")
    return text.strip()


def split_hebrew_sentences(text: str) -> list[str]:
    """Split a Hebrew summary paragraph into clean sentences."""
    cleaned = clean_summary_text(text)
    if not cleaned:
        return []

    # Protect parenthesized literal punctuation such as "(.)" from splitting.
    protected = re.sub(r"\(([.!?])\)", r"<<<PAREN_\1>>>", cleaned)

    parts = [p.strip() for p in _SENT_SPLIT_RE.split(protected) if p.strip()]
    sentences = [
        re.sub(r"<<<PAREN_([.!?])>>>", r"(\1)", part)
        for part in parts
    ]
    return sentences or [cleaned]


def process_file(file_path: Path, dry_run: bool = False) -> bool:
    """Update `summ_sents` in a single JSON file. Returns True if modified."""
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "summary" not in data:
        return False

    new_sents = split_hebrew_sentences(data["summary"])
    if data.get("summ_sents") == new_sents:
        return False

    if not dry_run:
        data["summ_sents"] = new_sents
        file_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return True


def collect_files(target: Path) -> list[Path]:
    """Return a list of target JSON files from a file or directory path."""
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(target.rglob("sample*.json"))
    raise FileNotFoundError(f"Target path not found: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-split `summary` into `summ_sents` and update JSON bundle file(s)."
    )
    parser.add_argument(
        "target",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent / "hebrew" / "inputs",
        help="Path to a bundle JSON file or directory (default: hebrew/inputs).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview how many files would be updated without writing changes.",
    )
    args = parser.parse_args()

    files = collect_files(args.target)
    updated = 0
    for file_path in files:
        if process_file(file_path, dry_run=args.dry_run):
            updated += 1

    mode = "Would update" if args.dry_run else "Updated"
    print(f"{mode} {updated}/{len(files)} file(s) from {args.target}")


if __name__ == "__main__":
    main()
