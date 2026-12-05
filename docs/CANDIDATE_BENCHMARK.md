# Candidate benchmark annotation

The generator creates **unlabeled** candidate sets from the repository's
transcribed 1966 DOCTOR script. It does not assign a preferred answer.

1. Create a UTF-8 text file with one user utterance per line. Lines beginning
   with `#` and blank lines are ignored.
2. Run:

   ```powershell
   python -m brain.build_candidate_benchmark --contexts data/benchmark_prompts.txt --out data/eliza_candidates_unlabeled.jsonl
   ```

3. Review every candidate set. Set `correct_index` to the zero-based index of
   the best response **only when one candidate is genuinely preferable**.
   If none is acceptable or the choice is ambiguous, leave it null and exclude
   that record from the labeled evaluation file.
4. Remove annotation-only fields (`annotation_note`, `source_script`,
   `source_line`) when moving reviewed records into the evaluation JSONL.
   Keep only `context`, `candidates`, and integer `correct_index`.

The generator starts a fresh script instance for each prompt, so candidates
are reproducible from the same initial reassembly state. This is useful for
controlled comparisons, but it does not model a multi-turn conversation.
Build a separate multi-turn benchmark before making claims about dialogue
continuity. Never treat the first candidate as automatically correct.
