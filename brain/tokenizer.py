"""A byte-level BPE tokenizer trained only on the supplied dialogue corpus."""
from __future__ import annotations

from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["[UNK]", "[PAD]", "[BOS]", "[EOS]", "[ELIZA_CONTEXT]",
                  "[ELIZA_TRACE]", "[ELIZA_SCRIPT_RESPONSE]", "[ELIZA_REPLY]",
                  "[USER_CORRECTIONS]"]


def train_tokenizer(texts, output: str | Path, vocab_size: int = 8000) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output))
    return tokenizer


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))
