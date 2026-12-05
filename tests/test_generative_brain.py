from eliza.core import ElizaScript
from brain.prompt import eliza_trace, build_prompt
from brain.prepare_oasst1 import make_pairs


SCRIPT = "data/scripts/doctor_1966.txt"


def test_trace_contains_real_script_match_without_advancing_rules():
    engine = ElizaScript.from_file(SCRIPT)
    before = [d.cursor for key in engine.keywords.values() for d in key.decompositions]
    trace = eliza_trace(engine, "I feel sad")
    after = [d.cursor for key in engine.keywords.values() for d in key.decompositions]
    assert trace["keyword"] in {"I", "FEEL"}
    assert trace["captures"]
    assert trace["pattern"]
    assert before == after


def test_prompt_includes_trace_script_anchor_and_corrections():
    prompt = build_prompt("USER: hello", {"keyword": "HELLO"},
                          "HOW DO YOU DO?", [("hello", "Hi there.")])
    assert "[ELIZA_TRACE]" in prompt
    assert "[ELIZA_SCRIPT_RESPONSE]" in prompt
    assert "Hi there." in prompt
    assert "[ELIZA_REPLY]" in prompt


def test_training_pair_has_script_candidate_and_trace():
    rows = [
        {"message_id": "u1", "parent_id": None, "role": "prompter",
         "lang": "en", "text": "I feel sad"},
        {"message_id": "a1", "parent_id": "u1", "role": "assistant",
         "lang": "en", "text": "I'm sorry you're feeling sad.", "review_result": True},
    ]
    item = next(make_pairs(rows, SCRIPT))
    assert item["context"] == "USER: I feel sad"
    assert item["eliza_trace"]["keyword"] in {"I", "FEEL"}
    assert item["script_candidate"]
    assert item["response"] == "I'm sorry you're feeling sad."
