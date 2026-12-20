"""The router case study, from the saved predictions and frozen test set of llm-query-router.

The synonyms are the ones in the router's own written rules. The router's scripts add a few more, so its published
repaired scores are one item higher (24.9 and 27.5 for the base).
"""

import json

import pytest

from formatgap import decompose, load_jsonl, load_outputs, load_spec
from formatgap.io import sha256


@pytest.fixture(scope="module")
def data():
    from conftest import ROUTER

    gold = load_jsonl(ROUTER / "data" / "test.jsonl")
    return {
        "gold": {i: r["label"] for i, r in gold.items()},
        "slices": {i: r["slices"] for i, r in gold.items()},
        "base": load_outputs(ROUTER / "data" / "base.jsonl", "raw"),
        "tuned": load_outputs(ROUTER / "data" / "tuned.jsonl", "raw"),
        "spec": load_spec(ROUTER / "spec.json"),
    }


@pytest.fixture(scope="module")
def report(data):
    return decompose(**data)


def points(estimate):
    return [round(100 * v, 1) for v in (estimate.value, *estimate.ci)]


def percent(estimate):
    return [round(100 * v) for v in (estimate.value, *estimate.ci)]


def test_test_set_is_the_one_the_router_froze(router):
    assert sha256(router / "data" / "test.jsonl") == \
        "bdf44c0feb6e0f2ff462dd02c0fb13ecfd0bc0592f278a8e62376b64198ac0e5"


def test_case_study_numbers(report):
    assert report.n == 189
    assert points(report.base) == [16.9, 12.3, 22.9] and points(report.tuned) == [59.8, 52.7, 66.5]
    spec, generous = report.overall["spec"], report.overall["generous"]
    assert [round(100 * v, 1) for v in (spec.base_repaired, spec.tuned_repaired)] == [24.3, 59.8]
    assert [round(100 * v, 1) for v in (generous.base_repaired, generous.tuned_repaired)] == [27.0, 65.1]
    assert points(spec.gain) == [42.9, 34.9, 50.8]
    assert points(spec.format) == [7.4, 3.7, 11.6] and points(spec.task) == [35.4, 27.0, 43.4]
    assert points(generous.format) == [4.8, -0.5, 9.5] and points(generous.task) == [38.1, 29.6, 46.0]
    assert percent(spec.format_share) == [17, 9, 27] and percent(generous.format_share) == [11, -1, 23]
    assert spec.task_p == pytest.approx(2.405361458283649e-14)


def test_ceiling(report):
    assert round(100 * report.ceiling.value, 1) == 55.0 and report.ceiling.invalid == 72
    assert round(report.ceiling.p, 2) == 0.41


def test_a_slice(report):
    x = report.slices["negation"]["generous"]
    assert x.n == 23 and percent(x.format_share) == [0, -67, 33] and x.dropped_resamples == 27
    assert report.slices["hint_driven"]["spec"].small


def test_every_item_agrees_with_the_router_scripts(router, data):
    """Same right/wrong and valid/invalid verdict per item, not only the same totals."""
    from formatgap import INVALID, json_match

    want = json.loads((router / "data" / "router_reference.json").read_text())
    for name in ("base", "tuned"):
        for mode in ("strict", "spec", "generous"):
            read = data["spec"].strict if mode == "strict" else lambda o, m=mode: data["spec"].repair(o, m)
            answers = [read(data[name][i]) for i in data["gold"]]
            pairs = zip(data["gold"].values(), answers, strict=True)
            right = [a is not INVALID and json_match()(g, a) for g, a in pairs]
            assert "".join(str(int(r)) for r in right) == want[f"{name}_{mode}"]
            assert "".join(str(int(a is not INVALID)) for a in answers) == want[f"{name}_{mode}_valid"]
