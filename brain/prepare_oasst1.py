"""Download and convert OASST1 message trees into dialogue ranking examples.

OASST1 is fetched from its pinned Hugging Face revision. Each training record
contains the conversation ancestors ending at a user prompt and the assistant
reply that followed it. No pretrained model or weights are downloaded.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

DATASET = "OpenAssistant/oasst1"
REVISION = "ce64ff01fbdce79f3e2113de946700d16c591d32"

def make_pairs(rows, max_context_messages=8):
    by_id = {row["message_id"]: row for row in rows}
    for row in rows:
        if row.get("role") != "assistant" or row.get("lang") != "en":
            continue
        if row.get("deleted") or row.get("review_result") is False:
            continue
        if not row.get("parent_id") or row["parent_id"] not in by_id:
            continue
        parent = by_id[row["parent_id"]]
        if parent.get("role") != "prompter" or parent.get("lang") != "en":
            continue
        chain = []
        current = parent
        visited = set()
        while current and current.get("message_id") not in visited:
            visited.add(current.get("message_id"))
            if current.get("lang") != "en" or current.get("deleted"):
                break
            role = current.get("role")
            if role not in {"prompter", "assistant"}:
                break
            chain.append(("USER" if role == "prompter" else "ASSISTANT",
                          current.get("text", "").strip()))
            parent_id = current.get("parent_id")
            current = by_id.get(parent_id) if parent_id else None
        chain.reverse()
        chain = [(role, text) for role, text in chain if text][-max_context_messages:]
        if not chain or chain[-1][0] != "USER":
            continue
        response = row.get("text", "").strip()
        if not response:
            continue
        context = "\n".join(f"{role}: {text}" for role, text in chain)
        yield {"context": context, "response": response}

def write_split(split, path):
    rows = [dict(item) for item in split]
    count = 0
    with path.open("w", encoding="utf-8") as out:
        for pair in make_pairs(rows):
            out.write(json.dumps(pair, ensure_ascii=False) + "\n")
            count += 1
    return count

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/oasst1"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset
    dataset = load_dataset(DATASET, revision=REVISION)
    counts = {}
    for split_name in ("train", "validation"):
        target = args.out_dir / f"{split_name}.jsonl"
        counts[split_name] = write_split(dataset[split_name], target)
        print(f"{split_name}: {counts[split_name]} dialogue pairs -> {target}")
    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "declared_license": "Apache-2.0 (dataset repository metadata)",
        "source": "https://huggingface.co/datasets/OpenAssistant/oasst1",
        "filters": ["English only", "assistant replies with an English prompter parent",
                    "exclude deleted messages", "exclude review_result=false"],
        "context": "up to 8 ancestor messages ending with the immediate user prompt",
        "counts": counts,
        "format": "JSONL {context,response}; UTF-8",
        "note": "Review source license and dataset terms before redistribution."
    }
    (args.out_dir / "provenance.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"provenance -> {args.out_dir / 'provenance.json'}")

if __name__ == "__main__":
    main()
