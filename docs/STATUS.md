# Build status

## Committed
- Python project metadata and console entry point.
- Verbatim transcribed 1966 DOCTOR script from the CACM appendix, with attribution in the source file.
- Script parser and matcher for standard rules, priorities, simple substitutions, keyword links, DLIST classes, wildcard groups, and numbered captures.
- One session pipeline: ELIZA produces response candidates; optional neural checkpoint ranks only those candidates.
- Persistent SQLite facts and correction examples with explicit commands.
- Random-initialized byte-level Transformer and dialogue-JSONL training path.
- Unit tests and GitHub Actions test workflow.

## Known limitations
- Full MAD/SLIP behavior is not reproduced.
- PRE reassembly rules and the original four-slot script MEMORY pre-recording behavior are not implemented yet.
- NEWKEY handling is basic: it advances to another matching keyword when a decomposition has no usable reassembly.
- Synonym/DLIST and pattern semantics still need comparison against the original program and expanded regression tests.
- The neural reranker has not been trained and must not be enabled without a checkpoint produced by the training script.
- No training corpus has been downloaded or licensed/curated.
- No local tests have been executed in this environment; CI is configured but has not yet reported a result.
- No Windows installer or release ZIP exists.

## Next milestones
1. Verify CI and repair any failing tests.
2. Implement PRE and the four-entry script MEMORY mechanism.
3. Build a licensed dataset preprocessing/download pipeline with provenance manifest.
4. Train on user's Windows GPU, evaluate held-out dialogue and context tests, and only then activate the neural ranker.
5. Package a Windows launcher after real local testing.
