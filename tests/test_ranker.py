import math

import pytest
import torch

from brain.model import TinyGPT
from brain.ranker import NeuralReranker


def make_checkpoint(path, *, trained=True):
    config = {
        "vocab_size": 256,
        "context": 64,
        "width": 16,
        "layers": 1,
        "heads": 4,
        "dropout": 0.0,
    }
    torch.manual_seed(7)
    model = TinyGPT(**config)
    torch.save({
        "model": model.state_dict(),
        "config": config,
        "random_init": True,
        "trained": trained,
    }, path)


def test_ranker_loads_checkpoint_and_scores_script_candidates(tmp_path):
    checkpoint = tmp_path / "brain.pt"
    make_checkpoint(checkpoint)
    ranker = NeuralReranker(checkpoint)
    candidates = [
        "DO YOU OFTEN FEEL THAT WAY?",
        "WHY DO YOU MENTION COMPUTERS?",
        "PLEASE GO ON.",
    ]
    scores = [ranker.score("USER: I feel lonely", candidate) for candidate in candidates]
    assert all(math.isfinite(score) for score in scores)
    assert ranker.choose("USER: I feel lonely", candidates) in candidates


def test_ranker_rejects_untrained_checkpoint(tmp_path):
    checkpoint = tmp_path / "untrained.pt"
    make_checkpoint(checkpoint, trained=False)
    with pytest.raises(ValueError, match="random-init training metadata"):
        NeuralReranker(checkpoint)


def test_ranker_handles_candidate_longer_than_context(tmp_path):
    checkpoint = tmp_path / "brain.pt"
    make_checkpoint(checkpoint)
    ranker = NeuralReranker(checkpoint)
    score = ranker.score("context " * 30, "candidate " * 30)
    assert math.isfinite(score)
