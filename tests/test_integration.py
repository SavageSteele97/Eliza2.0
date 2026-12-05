from eliza.session import ElizaSession

def test_explicit_memory_persists(tmp_path):
    script = tmp_path / "script.txt"
    script.write_text("(HELLO ((0) (HELLO THERE) (HOW ARE YOU))) (NONE ((0) (GO ON)))",
                      encoding="utf-8")
    db = tmp_path / "memory.sqlite3"
    first = ElizaSession(script, db)
    assert first.reply("/remember Toby | likes | astronomy") == "I WILL KEEP THAT IN MIND."
    second = ElizaSession(script, db)
    assert "Toby likes astronomy" in second.reply("/recall astronomy")

def test_script_candidates_are_the_reply_source(tmp_path):
    script = tmp_path / "script.txt"
    script.write_text("(HELLO ((0) (HELLO THERE) (HOW ARE YOU))) (NONE ((0) (GO ON)))",
                      encoding="utf-8")
    session = ElizaSession(script, tmp_path / "memory.sqlite3")
    assert session.reply("hello") in {"HELLO THERE.", "HOW ARE YOU."}
