from pathlib import Path

from eliza.core import ElizaScript


SCRIPT = Path("data/scripts/doctor_1966.txt")


def test_transcribed_1966_doctor_script_loads():
    script = ElizaScript.from_file(SCRIPT)
    assert script.initial.startswith("HOW DO YOU DO")
    assert "COMPUTER" in script.keywords
    assert "NONE" in script.keywords
    assert script.keywords["COMPUTER"].priority == 50


def test_computer_keyword_has_expected_first_reassembly():
    script = ElizaScript.from_file(SCRIPT)
    assert script.respond("computers worry me") == "DO COMPUTERS WORRY YOU."


def test_high_priority_keyword_wins_over_hello():
    script = ElizaScript.from_file(SCRIPT)
    assert script.respond("hello computers") == "DO COMPUTERS WORRY YOU."


def test_computer_reassemblies_rotate_between_turns():
    script = ElizaScript.from_file(SCRIPT)
    assert script.respond("computers worry me") == "DO COMPUTERS WORRY YOU."
    assert script.respond("computers worry me") == "WHY DO YOU MENTION COMPUTERS."


def test_none_fallback_rotates_when_no_keyword_matches():
    script = ElizaScript.from_file(SCRIPT)
    assert script.respond("xyzzy") == "I AM NOT SURE I UNDERSTAND YOU FULLY."
    assert script.respond("xyzzy") == "PLEASE GO ON."
