"""Evaluate trace-conditioned generation loss on a held-out dialogue split."""
from __future__ import annotations
import argparse, math
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from brain.model import TinyGPT
from brain.train import DialogueDataset
from brain.tokenizer import load_tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--jsonl", type=Path, default=Path("data/oasst1/validation.jsonl"))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if not payload.get("random_init") or not payload.get("trained"):
        raise SystemExit("Checkpoint metadata does not confirm completed random-init training.")
    tokenizer_path = args.checkpoint.parent / payload["tokenizer_file"]
    tokenizer = load_tokenizer(tokenizer_path)
    model = TinyGPT(**payload["config"]).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    data = DialogueDataset(args.jsonl, tokenizer, payload["config"]["context"])
    loader = DataLoader(data, batch_size=args.batch_size)
    total_loss, total_tokens = 0.0, 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            valid = y.ne(-100)
            if not valid.any():
                continue
            loss_sum = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                ignore_index=-100, reduction="sum")
            total_loss += float(loss_sum)
            total_tokens += int(valid.sum())
    if not total_tokens:
        raise SystemExit("Validation set produced no response tokens.")
    mean_loss = total_loss / total_tokens
    print(f"validation_response_tokens={total_tokens}")
    print(f"mean_nll_per_token={mean_loss:.4f}")
    print(f"perplexity_per_token={math.exp(min(mean_loss, 80)):.4f}")
    print("This measures held-out token prediction, not conversational quality.")


if __name__ == "__main__":
    main()
