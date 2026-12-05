from pathlib import Path

from eliza.core import ElizaScript


def test_script_loads_and_has_opening():
    script = ElizaScript.from_file(Path("data/scripts/tape.200"))
    assert "PLEASE TELL ME YOUR PROBLEM" in script.initial


def test_keyword_rule_responds():
    script = ElizaScript.from_file(Path("data/scripts/tape.200"))
    answer = script.respond("I am tired")
    assert answer
    assert isinstance(answer, str)
