"""Prepare multi-turn dialogue examples conditioned on the original ELIZA script."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from eliza.core import ElizaScript
from brain.prompt import eliza_trace

DATASET = "OpenAssistant/oasst1"
REVISION = "ce64ff01fbdce79f3e2113de946700d16c591d32"
DEFAULT_SCRIPT = Path("data/scripts/doctor_1966.txt")


def make_pairs(rows, script_path=DEFAULT_SCRIPT, max_context_messages=8):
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
        chain, current, visited = [], parent, set()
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
        chain = [(r, t) for r, t in reversed(chain) if t][-max_context_messages:]
        if not chain or chain[-1][0] != "USER":
            continue
        response = row.get("text", "").strip()
        if not response:
            continue
        context = "\n".join(f"{role}: {text}" for role, text in chain)
        # Match the runtime prompt format: calculate both trace and actual
        # script response using a fresh instance so dataset row order cannot
        # leak or mutate ELIZA's rotating reassembly/MEMORY state.
        engine = ElizaScript.from_file(script_path)
        trace = eliza_trace(engine, chain[-1][1])
        script_candidate = engine.respond(chain[-1][1])
        yield {"context": context, "eliza_trace": trace,
               "script_candidate": script_candidate, "response": response}


def write_split(split, path, script_path):
    count = 0
    with path.open("w", encoding="utf-8") as out:
        for pair in make_pairs([dict(item) for item in split], script_path):
            out.write(json.dumps(pair, ensure_ascii=False) + "\n")
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/oasst1"))
    parser.add_argument("--script", type=Path, default=DEFAULT_SCRIPT)
    args = parser.parse_args()
    if not args.script.is_file():
        raise SystemExit(f"ELIZA script not found: {args.script.resolve()}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset
    dataset = load_dataset(DATASET, revision=REVISION)
    counts = {}
    for split_name in ("train", "validation"):
        target = args.out_dir / f"{split_name}.jsonl"
        counts[split_name] = write_split(dataset[split_name], target, args.script)
        print(f"{split_name}: {counts[split_name]} trace-conditioned examples -> {target}")
    manifest = {
        "dataset": DATASET, "revision": REVISION,
        "declared_license": "Apache-2.0 (dataset repository metadata)",
        "source": "https://huggingface.co/datasets/OpenAssistant/oasst1",
        "filters": ["English only", "reviewed assistant replies with English prompter parent",
                    "exclude deleted messages", "exclude review_result=false"],
        "context": "up to 8 ancestor messages ending with the immediate user prompt",
        "eliza_conditioning": "keyword, priority, matched decomposition, captures, link path, script response",
        "counts": counts, "format": "JSONL {context,eliza_trace,script_candidate,response}; UTF-8",
        "note": "Review source license and dataset terms before redistribution."
    }
    (args.out_dir / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"provenance -> {args.out_dir / 'provenance.json'}")


if __name__ == "__main__":
    main()
