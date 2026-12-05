# ELIZA 2.0

ELIZA remains the live conversation engine. A randomly initialized neural language generator is integrated into each turn and generates free-form replies; it does not choose from a closed list of script responses.

## Architecture
1. The original DOCTOR script engine processes each message using keyword priorities, substitutions, links, DLIST classes, decomposition patterns, captures, reassembly, PRE and MEMORY.
2. A non-mutating trace exposes the selected keyword, priority, matched pattern, captures, keyword-link path and pending script memory.
3. The original script executes its response mechanism. Its result is supplied to the neural brain as a contextual anchor.
4. A from-scratch Transformer receives dialogue history, recalled facts, ELIZA's structured trace and the script response, then generates a new response token by token.
5. The generated response is used when available; otherwise the original script response is the fallback.

There is one conversation engine, not two chatbots alternating. The brain is not a response ranker and is not restricted to canned script sentences. No pretrained model weights or tokenizer are loaded.

## Install (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,data]"
```

## Prepare trace-conditioned training data
A pinned OpenAssistant OASST1 revision provides multi-turn dialogue examples. Each record contains context, the original ELIZA script's structured analysis of the latest user message, and the human assistant response. Dataset preparation does not download model weights.

```powershell
python -m brain.prepare_oasst1
```

Review data/oasst1/provenance.json and the dataset card/terms. Keep validation held out.

## Train from random initialization
Defaults are deliberately modest for an RTX 4060 Ti 8GB. This is a small from-scratch language model, not a pretrained general-knowledge model; useful quality depends on corpus size, training and evaluation.

```powershell
python -m brain.train --jsonl data/oasst1/train.jsonl --out checkpoints/eliza_brain.pt --epochs 5 --context 512 --width 256 --layers 4 --heads 8 --batch-size 8
```

This creates a checkpoint and a corpus-trained tokenizer beside it. Evaluate on the untouched validation split:

```powershell
python -m brain.evaluate --checkpoint checkpoints/eliza_brain.pt --jsonl data/oasst1/validation.jsonl
```

The reported token loss is a language-model metric, not proof of useful conversation; human multi-turn testing is still required.

## Run
```powershell
eliza2 --checkpoint checkpoints/eliza_brain.pt
```

Without a checkpoint, original rule-based ELIZA runs alone. With a trained checkpoint, the brain generates free-form responses conditioned on ELIZA's actual analysis and script response.

## Corrections and memory
Use /remember subject | fact | value to store a fact, /recall query to retrieve it, and /correct original user message | preferred response to store a correction. Corrections are persisted and included in the generation prompt; they are not falsely described as immediate weight updates. Reviewed corrections can be added to trace-conditioned training data before retraining.

## Verification
No trained checkpoint or quality improvement is claimed until corpus preparation, actual training, held-out evaluation and multi-turn human testing have completed.
