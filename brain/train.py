"""Train the brain from random initialization on a plain-text corpus.

Usage:
  python -m brain.train --text data/corpus.txt --out checkpoints/eliza_brain.pt
No pretrained weights or tokenizer are loaded. This baseline uses UTF-8 bytes
as tokens, so vocabulary is fixed at 256 and no tokenizer training is needed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from brain.model import TinyGPT


class ByteDataset(Dataset):
    def __init__(self, path: Path, context: int):
        self.data = torch.tensor(list(path.read_bytes()), dtype=torch.long)
        self.context = context
        if len(self.data) <= context:
            raise ValueError(f"Corpus must contain more than {context} bytes")

    def __len__(self):
        return len(self.data) - self.context

    def __getitem__(self, index):
        chunk = self.data[index:index + self.context + 1]
        return chunk[:-1], chunk[1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True, type=Path)
    parser.add_argument("--out", default=Path("checkpoints/eliza_brain.pt"), type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(20261204)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = ByteDataset(args.text, args.context)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=device.type == "cuda")
    model = TinyGPT(context=args.context, width=args.width,
                    layers=args.layers, heads=args.heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
        print(f"epoch {epoch}/{args.epochs} loss={total / max(1, len(loader)):.4f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": model.config,
                "training_bytes": len(ds.data), "random_init": True,
                "corpus_file": str(args.text)}, args.out)
    metadata = args.out.with_suffix(".json")
    metadata.write_text(json.dumps({
        "random_init": True, "config": model.config,
        "training_bytes": len(ds.data), "corpus_file": str(args.text),
        "epochs": args.epochs, "device": str(device)
    }, indent=2), encoding="utf-8")
    print(f"saved checkpoint: {args.out}")
    print(f"saved metadata: {metadata}")


if __name__ == "__main__":
    main()
