"""Neural ranking of ELIZA-authored responses; never a separate chatbot."""
from pathlib import Path
import torch
from brain.model import TinyGPT

class NeuralReranker:
    def __init__(self, checkpoint):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
        if not payload.get("random_init", False) or not payload.get("trained", False):
            raise ValueError("Refusing checkpoint without verified random-init training metadata")
        self.model = TinyGPT(**payload["config"]).to(self.device)
        self.model.load_state_dict(payload["model"])
        self.model.eval()
        self.context = self.model.config["context"]

    @torch.inference_mode()
    def score(self, context: str, candidate: str) -> float:
        prefix = ("DIALOGUE\n" + context + "\nELIZA_REPLY\n").encode("utf-8")
        target = candidate.encode("utf-8")
        joined = prefix + target
        if len(joined) < 2:
            return float("-inf")
        if len(joined) > self.context:
            keep = max(1, self.context - len(target))
            prefix = prefix[-keep:]
            joined = prefix + target
        if len(joined) > self.context:
            joined = joined[-self.context:]
            prefix_len = max(0, len(joined) - len(target))
        else:
            prefix_len = len(prefix)
        tokens = torch.tensor([list(joined[:-1])], dtype=torch.long, device=self.device)
        logits, _ = self.model(tokens)
        log_probs = torch.log_softmax(logits[0], dim=-1)
        start = max(0, prefix_len - 1)
        targets = torch.tensor(list(joined[1:]), dtype=torch.long, device=self.device)
        positions = torch.arange(start, len(joined) - 1, device=self.device)
        if positions.numel() == 0:
            return float("-inf")
        return float(log_probs[positions, targets[positions]].mean().item())

    def choose(self, context: str, candidates: list[str]) -> str:
        if len(candidates) <= 1:
            return candidates[0]
        return max(candidates, key=lambda item: self.score(context, item))
