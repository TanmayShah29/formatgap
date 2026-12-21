# Introducing formatgap: measuring what a fine-tune really learned

![Format explains 12 to 19% of the fine-tune's gain](format_gap_lead.png)

Fine-tuning a small model for structured output almost always produces a large accuracy jump. Part of that jump is the model learning the task. Part of it is the model learning to write valid output. Standard evals report one number and cannot tell the two apart, and none of the popular LLM eval-statistics libraries separates them.

**formatgap** is an open-source Python library that does. It splits any fine-tune's gain into a format part and a task part, with paired confidence intervals, in one command. Below is the first full case study: a Qwen2.5-1.5B LoRA that routes questions for SatQuery, a satellite-imagery assistant.

## Result: the model learned the task

Prompted, the base model gets 16.9% of 189 frozen test queries exactly right. Fine-tuned, it gets 59.8%. Format explains only 12% to 19% of that 42.9-point gain, and three independent methods agree:

| Method | Share of the gain that is format | 95% CI |
| --- | --- | --- |
| Spec-based repair | 19% | 10 to 29 |
| Generous repair | 12% | 0 to 25 |
| Constrained decoding | 12% | 6 to 21 |

Forcing valid JSON at generation time lifts the prompted model only from 16.9% to 22.2%, and the fine-tune stays 37.6 points ahead (p = 6e-15). Deployed with a regex fallback, the router reaches 65.1%, against 31.7% for the regex router it replaced.

## How formatgap works

1. Score both models strictly, exactly as you serve them.
2. Apply the same format repair to both models' raw outputs, and score again.
3. The part of the gap that disappears is format. What survives is task skill.

Every number comes with paired bootstrap CIs and McNemar tests, overall and per slice. It ships a spec-based repair and a generous one, and you can plug in your own, so the answer never hangs on one set of rules.

Two real queries show the difference:

| | "Is the ship anchoring off Havelock Island creating a strong radar signature?" | "Do I see a second ship anchored in the bay?" |
| --- | --- | --- |
| Prompted model | Right pipeline, but entity `ship` is not in the schema | Same invalid entity |
| After repair | `ship` becomes `maritime`: fully right | Valid, but still the wrong pipeline |
| Fine-tuned | Right | Right |
| Verdict | Format miss | Task miss |

## Try it on your fine-tune

```bash
pip install formatgap
formatgap run --base base.jsonl --tuned tuned.jsonl --gold test.jsonl --repair spec,generous
```

All you need is your test set and one JSONL of outputs per model. No GPU, no API keys. Add `--slice` for per-group results and `--card` for a ready-made section for your Hugging Face model card.

The test labels here were accepted only where two LLMs agreed, and the repair rules are mine, which is why formatgap reports more than one repair level. The numbers above come from the router repository; the bundled example in `examples/router/` uses a slightly smaller synonym list and gives 17% and 11%.

- Router code and every number above: https://github.com/TanmayShah29/llm-query-router
- Adapter: https://huggingface.co/TanmayShah29/satquery-router-qwen2.5-1.5b-lora
- Dataset: https://huggingface.co/datasets/TanmayShah29/satquery-router-decisions

formatgap is Apache-2.0. Issues, new repair strategies and case studies from other fine-tunes are welcome.
