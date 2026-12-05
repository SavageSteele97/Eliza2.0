"""Train a free-form dialogue generator from random initialization."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from brain.model import TinyGPT
from brain.prompt import build_prompt
from brain.tokenizer import train_tokenizer


class DialogueDataset(Dataset):
    def __init__(self, path, tokenizer, context):
        self.examples, self.context = [], context
        eos = tokenizer.token_to_id("[EOS]")
        if eos is None:
            raise ValueError("Tokenizer is missing [EOS]")
        for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item.get("context"), str) or not isinstance(item.get("response"), str):
                raise ValueError(f"line {line_no}: expected context and response strings")
            if not isinstance(item.get("eliza_trace"), dict):
                raise ValueError(f"line {line_no}: missing eliza_trace object")
            prompt_ids = tokenizer.encode(build_prompt(item["context"], item["eliza_trace"],
                item.get("script_candidate", ""))).ids
            response_ids = tokenizer.encode(item["response"]).ids[:max(1, context // 2)]
            if not response_ids:
                continue
            prompt_ids = prompt_ids[-max(1, context - len(response_ids) - 1):]
            self.examples.append((prompt_ids + response_ids + [eos], len(prompt_ids)))
        if not self.examples:
            raise ValueError("No usable trace-conditioned examples")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        seq, start = self.examples[index]
        x = torch.zeros(self.context, dtype=torch.long)
        y = torch.full((self.context,), -100, dtype=torch.long)
        vals = torch.tensor(seq, dtype=torch.long)
        n = min(len(vals), self.context)
        x[:n] = vals[:n]
        if n > 1:
            y[start-1:n-1] = vals[start:n]
        return x, y


def read_prompts(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            yield build_prompt(item.get("context", ""), item.get("eliza_trace", {}),
                               item.get("script_candidate", ""))
            yield item.get("response", "")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("checkpoints/eliza_brain.pt"))
    p.add_argument("--tokenizer-out", type=Path)
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    args = p.parse_args()
    tokenizer_path = args.tokenizer_out or args.out.with_suffix(".tokenizer.json")
    torch.manual_seed(20261204)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = train_tokenizer(read_prompts(args.jsonl), tokenizer_path, args.vocab_size)
    ds = DialogueDataset(args.jsonl, tokenizer, args.context)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    model = TinyGPT(vocab_size=tokenizer.get_vocab_size(), context=args.context,
                    width=args.width, layers=args.layers, heads=args.heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    for epoch in range(1, args.epochs + 1):
        total, steps = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        print(f"epoch {epoch}/{args.epochs} loss={total/max(1,steps):.4f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": model.config,
                "random_init": True, "trained": True, "training_examples": len(ds),
                "format": "eliza_trace_conditioned_generation_v1",
                "corpus_file": str(args.jsonl), "tokenizer_file": tokenizer_path.name}, args.out)
    print(f"saved generative brain: {args.out}")
    print(f"saved tokenizer: {tokenizer_path}")


if __name__ == "__main__":
    main()
