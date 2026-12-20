#!/bin/sh
# The router case study. Run from anywhere: sh examples/router/run.sh [extra formatgap options]
set -e
cd "$(dirname "$0")"
formatgap run --base data/base.jsonl --tuned data/tuned.jsonl --gold data/test.jsonl \
  --output-field raw --spec spec.json --repair spec,generous --slice slices \
  --base-name "Qwen2.5-1.5B, 12-shot" --tuned-name "Qwen2.5-1.5B + LoRA" "$@"
