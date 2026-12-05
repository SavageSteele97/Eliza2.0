import pytest

from brain.evaluate_ranking import evaluate_records


class FixedScorer:
    def __init__(self, scores):
        self.scores = scores

    def score(self, context, candidate):
        return self.scores[candidate]


def test_ranking_evaluator_reports_top1_and_mrr():
    records = [
        {"context": "I feel sad", "candidates": ["script reply A", "script reply B"], "correct_index": 1},
        {"context": "I feel alone", "candidates": ["script reply C", "script reply D", "script reply E"], "correct_index": 0},
    ]
    metrics = evaluate_records(FixedScorer({
        "script reply A": -0.5, "script reply B": -0.1,
        "script reply C": -0.2, "script reply D": -0.3, "script reply E": -0.4,
    }), records)
    assert metrics["examples"] == 2
    assert metrics["candidates"] == 5
    assert metrics["top1_accuracy"] == 1.0
    assert metrics["mean_reciprocal_rank"] == 1.0
    assert metrics["random_top1_baseline"] == pytest.approx((0.5 + 1 / 3) / 2)


def test_ranking_evaluator_rejects_bad_correct_index():
    with pytest.raises(ValueError, match="correct_index"):
        evaluate_records(FixedScorer({}), [
            {"context": "hello", "candidates": ["a", "b"], "correct_index": 2}
        ])


def test_ranking_evaluator_rejects_single_candidate():
    with pytest.raises(ValueError, match="at least two"):
        evaluate_records(FixedScorer({}), [
            {"context": "hello", "candidates": ["only one"], "correct_index": 0}
        ])
