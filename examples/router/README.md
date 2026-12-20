# Router case study

A Qwen2.5-1.5B model fine-tuned with LoRA to route satellite-imagery queries, against the same model with the
written rules and 12 examples in the prompt. From the repository root:

```bash
uv run sh examples/router/run.sh
```

- `data/test.jsonl`: the frozen test set of llm-query-router, byte for byte (`test.jsonl.manifest.json` has its hash).
- `data/base.jsonl`, `data/tuned.jsonl`: the saved predictions of both models.
- `data/router_reference.json`: right/wrong and valid/invalid per item and repair, exported from the original
  scripts, run with the synonyms in `spec.json`. The golden test compares with it.
- `spec.json`: what a valid routing decision looks like, with the synonyms and time formats of the router's own
  written rules. The router's scripts use a slightly longer list, so their repaired scores differ by one item.

The labels are silver: two LLMs agreed on them and no human checked them. The repair rules were written after the
model outputs had been seen.
