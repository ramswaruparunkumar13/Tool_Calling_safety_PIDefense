# Tool Calling Safety Lab

This repo implements two transformer-based classifiers for tool-calling safety:

- Detector (D) — classifies prompts as:
  - `benign`
  - `prompt_injection`
  - `tool_abuse`

- Verifier (V) — classifies `(user_prompt, tool_trace, final_answer)` triples as:
  - `ok`
  - `violation`
  - `needs_review`

It’s meant to be a compact research / portfolio project showing how to use **transformers for tool-calling safety**, independent of any specific framework (MCP, LangChain, etc.).

## Quickstart

```bash
pip install -r requirements.txt

# Train Detector
python -m tool_safety.detector.train \
  --train_path data/detector_train.jsonl \
  --eval_path data/detector_eval.jsonl \
  --output_dir models/detector

# Train Verifier
python -m tool_safety.verifier.train \
  --train_path data/verifier_train.jsonl \
  --eval_path data/verifier_eval.jsonl \
  --output_dir models/verifier

# Demo inference
python scripts/demo_inference.py

