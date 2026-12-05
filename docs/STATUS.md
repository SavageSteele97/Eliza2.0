# Build status

## Committed
- Initial project metadata and console entry point.
- Initial script-driven ELIZA parser/response scaffold.
- A reduced DOCTOR-style script sample.
- Random-initialized byte-level decoder Transformer and a local training script.
- SQLite memory and correction storage.
- Dataset license review notes.

## Not yet complete or verified
- The ELIZA script parser is not yet fully compatible with all operators in the 1965 scripts.
- The neural model is not yet integrated into response selection/generation.
- No corpus has been downloaded or curated.
- No training has been run; there are no weights/checkpoints.
- No five-minute dialogue, context-retention, memory, or repetition evaluations have been run.
- No Windows installer or release ZIP exists.

## Next engineering milestones
1. Finish and test historical script operators and parser semantics.
2. Connect the neural model to the same ELIZA turn pipeline (candidate scoring and/or constrained reassembly, not a second chatbot).
3. Add explicit fact extraction/confirmation and memory retrieval to the turn pipeline.
4. Build corpus preprocessing with provenance and licensing manifests.
5. Run controlled training, save checkpoints, and evaluate on held-out dialogue tasks.
6. Package only after automated tests and a real Windows run.
