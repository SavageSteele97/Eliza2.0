# Build status

## Committed
- Python project metadata and console entry point.
- Verbatim transcribed 1966 DOCTOR script from the CACM appendix.
- Script parser for keyword priorities, substitutions, keyword links, DLIST classes, wildcard groups, numbered captures, and rotating reassemblies.
- PRE reassembly execution and four-slot script MEMORY pre-recording/retrieval.
- One conversation pipeline: ELIZA generates candidate replies; an optional randomly initialized neural model ranks only those candidates.
- Persistent SQLite facts and corrections.
- Random-init byte-level Transformer, response-only training loop, held-out validation likelihood evaluator, and direct labeled candidate-ranking evaluator reporting top-1 accuracy, mean reciprocal rank, and random baseline.
- Pinned OASST1 preparation script that reconstructs multi-turn context and writes train/validation JSONL plus provenance.
- Regression tests for the original script, PRE, memory, and dataset reconstruction.
- GitHub Actions test workflow.

## Not yet verified or complete
- Latest GitHub Actions run completed successfully, including pytest. This confirms the current automated test suite passes, not full historical compatibility or Windows behavior.
- The parser is a Python reimplementation, not a bit-for-bit MAD/SLIP emulator. Golden regression cases now cover keyword priority, computer responses, reassembly rotation, and NONE fallback; broader transcript-level compatibility testing remains.
- Memory behavior is implemented as a four-entry queue with rotating templates; exact historical runtime scheduling still needs validation.
- The OASST1 corpus has not yet been downloaded on the user's PC. Its dataset card declares Apache-2.0; review its terms and provenance before redistribution.
- No neural checkpoint has been trained. A small ranker will only select among script-authored replies; it is not a general-knowledge chatbot.
- An unlabeled benchmark generator now creates candidate sets directly from the 1966 DOCTOR script. It intentionally assigns no preferred-response labels; human annotation and a multi-turn benchmark are still outstanding. The ranking evaluator has not been run against a trained checkpoint.
- No five-minute conversation evaluation has been run.
- No Windows release ZIP or installer exists.

## Next milestones
1. Keep CI green and fix regressions. The candidate generator, its tests, and annotation guide are committed; generator/test CI runs passed.
2. Compare script behavior against reference ELIZA test conversations.
3. Download/prepare OASST1 and record corpus counts and provenance.
4. Prepare a prompt bank, generate actual DOCTOR-script candidate sets, annotate defensible preferred replies, and create a separate multi-turn benchmark. Then train from random initialization and measure candidate-ranking accuracy.
5. Add memory-aware tests and run five-minute conversation trials.
6. Package only after verified Windows launch and tests.
