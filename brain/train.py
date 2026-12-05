"""Train on dialogue examples from scratch.

Input is JSONL with {"context": "...", "response": "..."} records.
The training target format matches NeuralReranker exactly. No pretrained
weights or tokenizer are loaded; the model is byte-level and random-init.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from brain.model import TinyGPT

PREFIX = "DIALOGUE\n"
SEPARATOR = "\nELIZA_REPLY\n"

class DialogueDataset(Dataset):
    def __init__(self, path: Path, context: int):
        self.examples = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item.get("context"), str) or not isinstance(item.get("response"), str):
                raise ValueError(f"line {line_no}: expected string context and response")
            prefix = (PREFIX + item["context"] + SEPARATOR).encode("utf-8")
            target = item["response"].encode("utf-8")
            if not target:
                continue
            if len(target) >= context:
                target = target[-(context - 1):]
                prefix = b""
            else:
                prefix = prefix[-(context - len(target)):]
            sequence = prefix + target
            if len(sequence) < 2:
                continue
            self.examples.append(sequence)
        if not self.examples:
            raise ValueError("No usable JSONL dialogue examples were found")
        self.context = context

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        seq = self.examples[index]
        x = torch.zeros(self.context, dtype=torch.long)
        y = torch.full((self.context,), -100, dtype=torch.long)
        values = torch.tensor(list(seq), dtype=torch.long)
        n = min(len(values), self.context)
        x[:n] = values[:n]
        y[:n-1] = values[1:n]
        # Only train on response bytes, not the prompt/context prefix.
        response_start = max(0, len(seq) - len(seq.split(SEPARATOR.encode("utf-8"))[-1]))
        y[:max(0, response_start-1)] = -100
        return x, y

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--jsonl", required=True, type=Path)
    p.add_argument("--out", default=Path("checkpoints/eliza_brain.pt"), type=Path)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--context", type=int, default=256)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    args=p.parse_args()
    torch.manual_seed(20261204)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds=DialogueDataset(args.jsonl,args.context)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True)
    model=TinyGPT(context=args.context,width=args.width,layers=args.layers,heads=args.heads).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    model.train()
    for epoch in range(1,args.epochs+1):
        total=0.0
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            _,loss=model(x,y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            total+=float(loss.detach())
        print(f"epoch {epoch}/{args.epochs} loss={total/max(1,len(loader)):.4f}")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"model":model.state_dict(),"config":model.config,
                "random_init":True,"training_examples":len(ds),
                "format":"dialogue_jsonl_v1","corpus_file":str(args.jsonl)},args.out)
    print(f"saved {args.out}")

if __name__=="__main__":
    main()
