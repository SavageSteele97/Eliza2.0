from pathlib import Path
from eliza.core import ElizaScript

def test_transcribed_1966_doctor_script_loads():
    path = Path("data/scripts/doctor_1966.txt")
    script = ElizaScript.from_file(path)
    assert script.initial.startswith("HOW DO YOU DO")
    assert "COMPUTER" in script.keywords
    assert "NONE" in script.keywords
    assert script.keywords["COMPUTER"].priority == 50

def test_original_script_computer_rule_generates_scripted_replies():
    script = ElizaScript.from_file("data/scripts/doctor_1966.txt")
    replies = script.response_candidates("computers worry me")
    assert replies
    assert all(isinstance(reply, str) and reply for reply in replies)
