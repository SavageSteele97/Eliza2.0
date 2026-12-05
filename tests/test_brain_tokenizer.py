from brain.tokenizer import train_tokenizer, load_tokenizer


def test_corpus_tokenizer_round_trip(tmp_path):
    path = tmp_path / "tokenizer.json"
    tokenizer = train_tokenizer(
        ["[ELIZA_REPLY]\nHello there.", "[ELIZA_REPLY]\nHow are you?"] * 3,
        path, vocab_size=300,
    )
    loaded = load_tokenizer(path)
    encoded = loaded.encode("Hello there.")
    assert encoded.ids
    assert loaded.decode(encoded.ids) == "Hello there."
