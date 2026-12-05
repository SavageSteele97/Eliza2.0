# ELIZA 2.0

A clean project to integrate a randomly initialized neural language model into a faithful modern implementation of Joseph Weizenbaum's original ELIZA conversation mechanisms.

## Non-negotiable design
- ELIZA's keyword priority, decomposition patterns, reassembly rules, synonym links, pronoun transformations, and script-driven behavior remain the conversation engine.
- The neural model is initialized randomly and trained from scratch. No pretrained LLM is loaded.
- The neural component is called by the same conversation engine; there are not two chatbots alternating turns.
- Persistent memory and user corrections are stored locally.
- The original 1965 MAD/SLIP source restoration is the historical reference: https://github.com/rupertl/eliza-ctss
- Original source and scripts are not to be silently replaced with a modern imitation.

## Current status
This repository is being built in stages. The first milestone is a testable Python conversation engine and a small from-scratch neural training pipeline. No trained weights are included until an actual training run has completed.

## Target machine
Windows 10/11, Python 3.11+, NVIDIA CUDA GPU. Initial model configuration is deliberately modest for an RTX 4060 Ti 8GB.

## Planned layout
- `eliza/`: script parser, keyword/pattern engine, session orchestration
- `brain/`: randomly initialized Transformer, tokenizer, training and checkpointing
- `memory/`: persistent local conversation memory and corrections
- `tests/`: deterministic ELIZA behavior and integration tests
- `data/`: user-downloaded, license-tracked training corpora (not committed by default)

## Historical source and licensing
The `rupertl/eliza-ctss` restoration documents that the ELIZA and SLIP source was released under CC0 with permission from Weizenbaum's estate; emulator components have separate MIT licensing. See that project's README and reconstruction card before copying source files. This project will implement a modern compatible engine rather than bundle unrelated emulator components.

## Build status
Scaffold in progress. Nothing in this repository should be described as trained, validated, or release-ready until test logs and checkpoints exist.


## Run the rule engine

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
eliza2
```

The default script is the transcribed 1966 DOCTOR appendix. The parser currently implements the documented subset of the script format, including PRE handling and a four-entry rotating MEMORY queue. Historical scheduling compatibility remains under test.

## Train the optional neural ranker

Prepare a UTF-8 JSONL file with one record per line:

```json
{"context":"USER: I feel lonely\nELIZA: PLEASE TELL ME MORE.","response":"DO YOU OFTEN FEEL LONELY?"}
```

Then train from random initialization:

```powershell
python -m brain.train --jsonl data/dialogue_train.jsonl --out checkpoints/eliza_brain.pt --epochs 5
```

After a real training run, launch with:

```powershell
eliza2 --checkpoint checkpoints/eliza_brain.pt
```

Do not enable the ranker with an untrained or random checkpoint. A small model trained on a small dialogue corpus is not a general-knowledge LLM; the ranker only chooses among replies written by the ELIZA script.


## Prepare the dialogue corpus

The optional corpus pipeline downloads the pinned OpenAssistant OASST1 revision, filters for English reviewed messages, reconstructs up to eight prior turns, and writes train/validation JSONL plus a provenance manifest. It does not download model weights.

```powershell
python -m pip install -e ".[data]"
python -m brain.prepare_oasst1
```

Review `data/oasst1/provenance.json` and the source dataset terms before redistributing processed data. Train the from-scratch ranker using:

```powershell
python -m brain.train --jsonl data/oasst1/train.jsonl --out checkpoints/eliza_brain.pt --epochs 5
```

The validation split is reserved for evaluation; do not train on it.

Evaluate on the held-out validation split (not used for training):

```powershell
python -m brain.evaluate --checkpoint checkpoints/eliza_brain.pt --jsonl data/oasst1/validation.jsonl
```

The reported byte-level perplexity measures held-out response prediction only. It does not prove conversational quality; the separate multi-turn ELIZA tests remain necessary.

## Evaluate candidate ranking directly

The brain's runtime job is to rank replies authored by the ELIZA script. Build a labeled JSONL benchmark where each record contains a dialogue context, at least two actual script-generated candidate replies, and the index of the preferred reply:

```json
{"context":"USER: I feel lonely\nELIZA: HOW LONG HAVE YOU FELT LONELY?","candidates":["DO COMPUTERS WORRY YOU?","DO YOU OFTEN FEEL LONELY?","WHY DO YOU SAY THAT?"],"correct_index":1}
```

Run the direct ranking evaluation:

```powershell
python -m brain.evaluate_ranking --checkpoint checkpoints/eliza_brain.pt --jsonl data/eliza_ranking_eval.jsonl
```

It reports top-1 accuracy, mean reciprocal rank, and a random-choice baseline. This benchmark must contain real ELIZA-generated candidates with a defensible preferred-reply label. OASST1 validation perplexity is not a substitute, and ranking scores on a hand-built benchmark do not by themselves establish general conversational quality.
