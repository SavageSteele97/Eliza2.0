"""Measure whether the trained brain ranks a labeled best reply first.

Input JSONL records have: {"context": "...", "candidates": ["...", "..."],
"correct_index": 0}. Candidates should be replies authored by the ELIZA script
for a context, with the preferred reply labeled by a human/reference rubric.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from brain.ranker import NeuralReranker


def evaluate_records(scorer, records):
    if not records:
        raise ValueError("No ranking examples supplied")
    reciprocal_ranks = []
    correct_first = 0
    candidate_total = 0
    for line_no, item in enumerate(records, 1):
        context = item.get("context")
        candidates = item.get("candidates")
        correct_index = item.get("correct_index")
        if not isinstance(context, str):
            raise ValueError(f"record {line_no}: context must be a string")
        if not isinstance(candidates, list) or len(candidates) < 2:
            raise ValueError(f"record {line_no}: candidates must contain at least two replies")
        if any(not isinstance(candidate, str) or not candidate for candidate in candidates):
            raise ValueError(f"record {line_no}: every candidate must be a non-empty string")
        if not isinstance(correct_index, int) or isinstance(correct_index, bool) or not 0 <= correct_index < len(candidates):
            raise ValueError(f"record {line_no}: correct_index is outside candidates")
        scores = [scorer.score(context, candidate) for candidate in candidates]
        order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        rank = order.index(correct_index) + 1
        correct_first += int(rank == 1)
        reciprocal_ranks.append(1.0 / rank)
        candidate_total += len(candidates)
    count = len(reciprocal_ranks)
    return {
        "examples": count,
        "candidates": candidate_total,
        "top1_accuracy": correct_first / count,
        "mean_reciprocal_rank": sum(reciprocal_ranks) / count,
        "random_top1_baseline": sum(1.0 / len(item["candidates"]) for item in records) / count,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate ELIZA candidate ranking")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--jsonl", type=Path, required=True,
                        help="Labeled context/candidates/correct_index JSONL")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    scorer = NeuralReranker(args.checkpoint)
    metrics = evaluate_records(scorer, records)
    for key, value in metrics.items():
        print(f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}")


if __name__ == "__main__":
    main()
