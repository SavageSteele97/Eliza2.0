"""Free-form response generation from a randomly initialized, trained brain."""
from __future__ import annotations

from pathlib import Path
import torch

from brain.model import TinyGPT
from brain.prompt import build_prompt
from brain.tokenizer import load_tokenizer


class NeuralBrain:
    def __init__(self, checkpoint: str | Path):
        self.checkpoint = Path(checkpoint)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
        if not payload.get("random_init") or not payload.get("trained"):
            raise ValueError("Refusing an untrained or non-random-init brain checkpoint")
        tokenizer_path = self.checkpoint.parent / payload["tokenizer_file"]
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Brain tokenizer not found: {tokenizer_path}")
        self.tokenizer = load_tokenizer(tokenizer_path)
        self.model = TinyGPT(**payload["config"]).to(self.device)
        self.model.load_state_dict(payload["model"])
        self.model.eval()
        self.context = int(self.model.config["context"])
        self.eos_id = self.tokenizer.token_to_id("[EOS]")

    @torch.inference_mode()
    def generate(self, context: str, trace: dict, script_candidate: str,
                 corrections=None, max_new_tokens: int = 96,
                 temperature: float = 0.8, top_p: float = 0.92) -> str:
        prompt = build_prompt(context, trace, script_candidate, corrections)
        ids = self.tokenizer.encode(prompt).ids
        if len(ids) >= self.context:
            ids = ids[-(self.context - 1):]
        tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            window = tokens[:, -self.context:]
            logits, _ = self.model(window)
            scores = logits[0, -1, :] / max(temperature, 1e-4)
            sorted_scores, sorted_indices = torch.sort(scores, descending=True)
            probabilities = torch.softmax(sorted_scores, dim=-1)
            cumulative = torch.cumsum(probabilities, dim=-1)
            remove = cumulative - probabilities > top_p
            sorted_scores[remove] = float("-inf")
            filtered = torch.full_like(scores, float("-inf"))
            filtered.scatter_(0, sorted_indices, sorted_scores)
            next_id = int(torch.multinomial(torch.softmax(filtered, dim=-1), 1).item())
            if next_id == self.eos_id:
                break
            generated.append(next_id)
            tokens = torch.cat([tokens, torch.tensor([[next_id]], device=self.device)], dim=1)
        answer = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        answer = " ".join(answer.split())
        if answer and answer[-1] not in ".!?":
            answer += "."
        return answer
