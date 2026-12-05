# Build status

## Implemented on brain/generative-integration
- Original 1966 DOCTOR script transcription and script-driven engine retained.
- Non-mutating trace interface for keyword, priority, matched decomposition, captures, link path and pending script memory.
- Free-form neural generation conditioned on dialogue context, ELIZA trace, script response and saved corrections.
- Corpus-trained byte-level BPE tokenizer; no pretrained tokenizer or model weights.
- Random-init Transformer training pipeline for trace-conditioned response generation.
- OASST1 preparation emits context, eliza_trace and response records.
- Session executes original ELIZA mechanisms every turn and passes analysis/result to the generator. Generated text is not selected from a fixed candidate list.
- SQLite facts and corrections retained.

## Not yet verified
- Branch has not passed CI or local Windows tests.
- OASST1 has not been downloaded/prepared.
- No neural weights have been trained.
- No held-out quality, multi-turn conversation, or correction-learning improvement has been measured.
- The small from-scratch model is not yet demonstrated to be useful; model size, tokenizer, context, schedule and data may need iteration.
- Python ELIZA remains a modern script implementation, not a bit-for-bit MAD/SLIP emulator.

## Verification gates
1. Unit tests for trace extraction, tokenizer, generation and integrated session.
2. GitHub Actions pass.
3. Download corpus and verify provenance/counts.
4. Train from random initialization on training split only.
5. Evaluate held-out response loss and human-rated multi-turn conversations.
6. Test Windows launch with trained checkpoint before packaging.
