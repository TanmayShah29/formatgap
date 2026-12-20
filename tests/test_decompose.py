import numpy as np
import pytest

from formatgap import DataError, decompose, markdown, model_card
from formatgap.decompose import bucket, split_gain

N = 200
GOLD = {str(i): ("yes", "no")[i % 2] for i in range(N)}
OTHER = {"yes": "no", "no": "yes"}


def run(make):
    return {i: make(int(i), g) for i, g in GOLD.items()}


def test_gain_that_is_all_format():
    base = run(lambda k, g: g if k < 60 else f"{g.upper()}!")
    report = decompose(GOLD, base, GOLD)
    for x in report.overall.values():
        assert x.format_share.value == pytest.approx(1) and x.format_share.ci == pytest.approx((1, 1))
        assert x.format.value == pytest.approx(0.7) and x.task.value == 0 and x.task_p == 1
    assert report.buckets["spec"] == {"both_right": 60, "format_gain": 140, "task_gain": 0, "format_loss": 0,
                                      "task_loss": 0, "both_wrong": 0}
    assert report.ceiling.value == 1 and report.ceiling.invalid == 140


def test_gain_that_is_all_task():
    base = run(lambda k, g: g if k < 60 else OTHER[g])
    report = decompose(GOLD, base, GOLD)
    for x in report.overall.values():
        assert x.format_share.value == pytest.approx(0) and x.format_share.ci == pytest.approx((0, 0))
        assert x.task.value == pytest.approx(0.7) and x.task_p < 1e-9
    assert report.buckets["spec"]["task_gain"] == 140 and report.ceiling.value == pytest.approx(0.3)


def test_half_and_half_and_parts_add_up():
    base = run(lambda k, g: g if k < 100 else g.upper() if k < 150 else OTHER[g])
    x = decompose(GOLD, base, GOLD).overall["spec"]
    assert x.format_share.value == pytest.approx(0.5)
    assert x.format_share.ci[0] < 0.5 < x.format_share.ci[1]
    assert x.format.value + x.task.value == pytest.approx(x.gain.value)


def test_same_repair_is_given_to_the_tuned_model():
    shouting = run(lambda k, g: g.upper())
    x = decompose(GOLD, shouting, shouting, repairs=["spec"]).overall["spec"]
    assert x.base_repaired == x.tuned_repaired == 1
    assert x.format_share.value is None and x.format_share.ci is None and x.dropped_resamples == 2000


def test_resamples_without_a_gain_are_dropped_and_counted():
    rng = np.random.default_rng(0)
    b, t = rng.random(30) < 0.4, rng.random(30) < 0.55
    x = split_gain(b, t, b, t)
    draws = np.random.default_rng(0)
    losses = sum((t[ix].sum() - b[ix].sum()) <= 0 for ix in (draws.integers(0, 30, 30) for _ in range(2000)))
    assert x.dropped_resamples == losses > 0


def test_slices_small_groups_and_holm():
    base = run(lambda k, g: g if k % 3 else OTHER[g])
    slices = {i: ["all", "few"] if int(i) < 10 else "all" for i in GOLD}
    report = decompose(GOLD, base, GOLD, slices=slices)
    assert {s: by["spec"].n for s, by in report.slices.items()} == {"all": N, "few": 10}
    assert report.slices["few"]["spec"].small and not report.slices["all"]["spec"].small
    for by in report.slices.values():
        assert by["spec"].task_p <= by["spec"].task_p_holm <= 1
    text = markdown(report, "b|ase", "tuned")
    assert "few (small n)" in text and "Holm p" in text


def test_user_callable_and_unknown_validity():
    gold = {str(i): i for i in range(20)}
    base = {i: f"The answer is {g}" for i, g in gold.items()}
    tuned = {i: str(g) for i, g in gold.items()}

    def last_number(output):
        words = output.split()
        return int(words[-1]) if words[-1].isdigit() else None

    report = decompose(gold, base, tuned, repairs={"last_number": last_number})
    assert report.overall["last_number"].format_share.value == pytest.approx(1)
    assert report.ceiling is None and "Ceiling" not in markdown(report)
    with pytest.raises(DataError, match="need a spec"):
        decompose(gold, base, tuned)


def test_bucket_covers_every_case():
    assert bucket(True, False, True, True) == "format_loss" and bucket(True, False, True, False) == "task_loss"
    assert bucket(False, True, True, True) == "format_gain" and bucket(False, False, True, True) == "both_wrong"


def test_mismatched_ids_and_gold_that_breaks_the_spec():
    from formatgap import LabelSpec

    with pytest.raises(DataError, match="base run"):
        decompose(GOLD, {"0": "yes"}, GOLD)
    with pytest.raises(DataError, match="gold labels break the spec"):
        decompose(GOLD, GOLD, GOLD, spec=LabelSpec(["yes"]))


def test_model_card():
    base = run(lambda k, g: g if k < 100 else g.upper())
    card = model_card(decompose(GOLD, base, GOLD), "base-model")
    assert "100% [100, 100] (spec repair)" in card and "base-model scores 50.0%" in card


def test_runaway_nesting_without_a_spec():
    gold = {"1": {"a": 1}, "2": {"a": 2}}
    base = {"1": "[" * 100_000, "2": '{"a": 2}'}
    report = decompose(gold, base, gold, repairs={"none": lambda output: None})
    assert report.base.value == 0.5
