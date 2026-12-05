"""Generate unlabeled candidate sets from the actual 1966 DOCTOR script.

Each non-empty input line is one user turn. A fresh script instance is used for
each turn so reassembly cursors start from the same documented initial state.
The output is an annotation template, not a labeled training/evaluation set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eliza.core import ElizaScript

DEFAULT_SCRIPT = Path("data/scripts/doctor_1966.txt")


def build_records(contexts, script_path=DEFAULT_SCRIPT):
    """Yield candidate sets for user turns; never invent preference labels."""
    source = Path(script_path).read_text(encoding="utf-8")
    for line_no, raw in enumerate(contexts, 1):
        utterance = raw.strip()
        if not utterance or utterance.startswith("#"):
            continue
        engine = ElizaScript(source)
        candidates = engine.response_candidates(utterance)
        candidates = list(dict.fromkeys(candidates))
        if len(candidates) < 2:
            continue
        yield {
            "context": f"USER: {utterance}",
            "candidates": candidates,
            "correct_index": None,
            "annotation_note": "Set correct_index to the zero-based preferred candidate; leave null if none is acceptable.",
            "source_script": str(script_path).replace("\\", "/"),
            "source_line": line_no,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Create an unlabeled candidate annotation file from the 1966 DOCTOR script"
    )
    parser.add_argument("--contexts", type=Path, required=True,
                        help="UTF-8 text file: one user utterance per line; # starts a comment")
    parser.add_argument("--out", type=Path, default=Path("data/eliza_candidates_unlabeled.jsonl"))
    parser.add_argument("--script", type=Path, default=DEFAULT_SCRIPT)
    args = parser.parse_args()

    records = list(build_records(
        args.contexts.read_text(encoding="utf-8").splitlines(), args.script
    ))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} unlabeled candidate sets -> {args.out}")
    print("No preference labels were assigned. Human annotation is required before evaluation.")


if __name__ == "__main__":
    main()
