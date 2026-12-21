# formatgap

Your fine-tune beats its base model. Did it learn the task, or did it only learn to answer in the right format?

Strict scoring cannot tell. A base model that answers `{"entities": ["ship"]}` where the schema wants `"maritime"`
gets nothing, even if it understood the question. formatgap repairs the format of both models' answers with the
same rules, scores again, and splits the gain:

| Part | Meaning |
|---|---|
| gain | tuned minus base, scored as written |
| task part | tuned minus base, after the same repair on both |
| format part | gain minus task part: what disappears once format is forgiven |
| format share | format part / gain |

Everything comes with paired bootstrap intervals, because both models answered the same items.

Case study: [a Qwen2.5-1.5B router fine-tune](docs/case-study-satquery-router.md), where format explains only 12% to 19% of the gain.

## Quickstart

```bash
pip install formatgap
```

You need a test set and one output file per model, all JSONL with the same ids.

```bash
cat > test.jsonl <<'EOF'
{"id": 1, "label": "positive"}
{"id": 2, "label": "negative"}
{"id": 3, "label": "positive"}
{"id": 4, "label": "negative"}
EOF
cat > base.jsonl <<'EOF'
{"id": 1, "output": "positive"}
{"id": 2, "output": "Negative."}
{"id": 3, "output": "negative"}
{"id": 4, "output": "The answer is negative"}
EOF
cat > tuned.jsonl <<'EOF'
{"id": 1, "output": "positive"}
{"id": 2, "output": "negative"}
{"id": 3, "output": "positive"}
{"id": 4, "output": "negative"}
EOF
formatgap freeze test.jsonl
formatgap run --base base.jsonl --tuned tuned.jsonl --gold test.jsonl --repair spec,generous
```

The base scores 25% as written, 50% after the spec repair (`Negative.`) and 75% after the generous one
(`The answer is negative`). So 33% or 67% of the gain is format, depending on how much you forgive. Four items are
only enough to show the mechanics: look at the intervals.

`freeze` stores the SHA-256 of the test set in `test.jsonl.manifest.json`. `run` refuses a test set that changed
since, and runs whose ids do not match it exactly.

Useful options: `--slice FIELD` for results per group, `--spec FILE` for JSON answers, `--out`, `--json`, `--card`
(a section for a Hugging Face model card) and `--items` (which items were format and which were task).

## Repairs

- `spec` applies what your spec says: letter case, punctuation and plural endings, listed synonyms, listed
  rewrites, JSON with text or a code fence around it.
- `generous` also guesses: a label named anywhere in the text, missing fields filled in, unknown values dropped. It
  gives some task decisions away for free, and it does not understand negation ("not positive" names `positive`).
- `module:function` is your own function. It gets one model output and returns the answer, or `None`.

Report more than one, so that the conclusion does not hang on one choice of rules. No repair sees the gold label, and
the two built-in repairs never change an answer that is already valid.

## Writing a spec

Plain text labels need no spec: the allowed labels default to those in the test set. To add synonyms:

```json
{"labels": ["positive", "negative"], "synonyms": {"positive": ["favourable"]}}
```

For JSON answers, describe each field:

```json
{
  "fields": {
    "intent": {"type": "label", "allowed": ["search", "buy"]},
    "tags": {"type": "set", "allowed": ["red", "blue"], "synonyms": {"red": ["crimson"]}, "unknown": "drop"},
    "year": {"type": "pattern", "pattern": "\\d{4}", "nullable": true, "rewrites": [["^year ", ""]]},
    "urgent": {"type": "bool"}
  }
}
```

Types are `label`, `set`, `pattern`, `bool`, `number` and `any`. In a `set`, `"unknown": "drop"` lets the spec repair
drop unknown values, and `"exclude": "intent"` forbids repeating the value of another field. Rewrites are
case-insensitive regular expressions. All of them are applied, in order, to a value that breaks the pattern; `generous_rewrites` are for the
generous repair only. `requires` states rules between fields. [examples/router/spec.json](examples/router/spec.json)
uses all of them.

## In Python

```python
from formatgap import decompose, markdown

report = decompose(gold, base, tuned, repairs={"mine": my_function}, scorer=my_scorer)  # dicts keyed by id
print(report.overall["mine"].format_share)
print(markdown(report))
```

A scorer is any function `(gold, prediction) -> bool`. The default is all fields for JSON (lists in any order) and
exact match for the rest.

## Case study: a query router

Qwen2.5-1.5B with a LoRA against the same model with the rules and 12 examples in the prompt, on 189 frozen test
queries. Run it with `uv run sh examples/router/run.sh`.

| Scoring | Base | Tuned | Format part | Task part | Format share |
|---|---|---|---|---|---|
| as written | 16.9% | 59.8% | | | |
| spec repair | 24.3% | 59.8% | +7.4 [3.7, 11.6] | +35.4 [27.0, 43.4] | 17% [9, 27] |
| generous repair | 27.0% | 65.1% | +4.8 [-0.5, 9.5] | +38.1 [29.6, 46.0] | 11% [-1, 23] |

Most of the 42.9-point gain is task skill. The ceiling says how far format alone could go: if all 72 invalid answers
of the base model had been right, it would score 55.0%. The tuned model's 59.8% is not significantly above that bound
(exact McNemar p = 0.41), so the ceiling alone does not settle it. The repairs do.

The test labels are silver (two LLMs agreed, no human checked them), and the repair rules were written after the
outputs had been seen. The synonyms here are only those in the router's own written rules. The router repository
reports 19% and 12%, because its scripts use a slightly longer synonym list, which changes one test item.

## Caveats

- The split depends on the repair rules. Write them before you look at the outputs, and say so if you did not.
- The format share is a ratio. It is undefined without a gain, and resamples without one are dropped and counted,
  which makes its interval optimistic. The parts in points have no such problem.
- A negative format part means that the repair helped the tuned model more than the base.
- The ceiling is a bound, not a system: it assumes that every invalid answer would have been right. It needs a spec.
- Slices are small sooner than you think. Rows with fewer than 15 items are marked, and the Holm column corrects the
  p-values for the number of slices, separately for each repair.
- The intervals cover the choice of test items. They do not cover training seeds, sampling or wrong labels.

## Development

```bash
uv run pytest
uv run ruff check .
```

Apache-2.0. See [CITATION.cff](CITATION.cff) to cite it.
