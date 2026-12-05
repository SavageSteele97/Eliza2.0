# Training data policy

Do not assume a dataset's license covers every item or contributor right. Before using any corpus, record its source URL, version, license, date retrieved, and any content-level restrictions. Do not mix non-commercial-only data into a project that may later be commercialized.

## Candidate: OpenAssistant OASST1
- Dataset card: https://huggingface.co/datasets/OpenAssistant/oasst1
- Repository: https://github.com/LAION-AI/Open-Assistant
- Human-authored multi-turn assistant conversations.
- Review the current dataset card and license files before downloading or training. Dataset availability and stated license are not a substitute for checking third-party content provenance.

## Excluded from the initial commercial-compatible set
DailyDialog is published under CC BY-NC-SA 4.0, which carries a non-commercial restriction. Do not include it in a commercial-compatible training mix without a separate rights analysis and permission.

## Important limitation
OASST1 is a dialogue/instruction dataset, not a broad factual encyclopedia. Training on it alone cannot be expected to make a small randomly initialized model a reliable general-knowledge assistant. Add a separately licensed general text corpus and evaluate factual behavior before making knowledge claims.
