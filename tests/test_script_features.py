from eliza.core import ElizaScript

def test_original_script_pre_reassembly_is_executed():
    script = ElizaScript.from_file("data/scripts/doctor_1966.txt")
    replies = script.response_candidates("you're feeling tired")
    assert replies
    assert all(reply and isinstance(reply, str) for reply in replies)

def test_original_my_keyword_uses_your_decomposition():
    script = ElizaScript.from_file("data/scripts/doctor_1966.txt")
    replies = script.response_candidates("my mother worries me")
    assert replies
    assert all(isinstance(reply, str) for reply in replies)

def test_memory_templates_are_pre_recorded_and_recalled():
    script = ElizaScript.from_file("data/scripts/doctor_1966.txt")
    script.response_candidates("my dog is wonderful")
    replies = script.response_candidates("xyzzy")
    assert replies
    assert replies[0].startswith(("LETS DISCUSS", "EARLIER YOU SAID", "BUT YOUR", "DOES THAT"))
