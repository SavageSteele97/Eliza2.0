import json

from brain.build_candidate_benchmark import build_records


def test_builder_uses_real_script_candidates_and_leaves_labels_unset():
    records = list(build_records(
        ["computers worry me", "I feel sad"],
        "data/scripts/doctor_1966.txt",
    ))
    computer = next(item for item in records if item["context"] == "USER: computers worry me")
    assert computer["candidates"][0] == "DO COMPUTERS WORRY YOU."
    assert len(computer["candidates"]) >= 2
    assert computer["correct_index"] is None
    assert computer["source_script"] == "data/scripts/doctor_1966.txt"


def test_builder_skips_comments_and_blank_lines():
    records = list(build_records(
        ["", "# comment", "computers worry me"],
        "data/scripts/doctor_1966.txt",
    ))
    assert len(records) == 1
    assert records[0]["context"] == "USER: computers worry me"
