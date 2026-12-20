import json

import pytest

from formatgap import INVALID, LabelSpec, RecordSpec, exact_match, json_match, load_spec

LABELS = LabelSpec(["positive", "negative", "not_sure"], {"positive": ["favourable"]})


@pytest.mark.parametrize("text, strict, spec, generous", [
    ("positive", "positive", "positive", "positive"),
    (" positive\n", "positive", "positive", "positive"),
    ("Positive.", INVALID, "positive", "positive"),
    ("favourable", INVALID, "positive", "positive"),
    ("The answer is negative.", INVALID, INVALID, "negative"),
    ("positive or negative", INVALID, INVALID, INVALID),
    ("positively", INVALID, INVALID, INVALID),
    ("", INVALID, INVALID, INVALID),
    (None, INVALID, INVALID, INVALID),
])
def test_labels(text, strict, spec, generous):
    assert [LABELS.strict(text), LABELS.repair(text, "spec"), LABELS.repair(text, "generous")] == [
        strict, spec, generous]


def test_longest_label_wins_and_ambiguous_keys_are_dropped():
    nli = LabelSpec(["entailment", "not_entailment"])
    assert nli.repair("I think: not entailment", "generous") == "not_entailment"
    c = LabelSpec(["C", "C++"])
    assert c.strict("C++") == "C++" and c.repair("c", "spec") == "C"
    assert c.repair("c.", "generous") is INVALID  # C or C++? Only letter case may differ


def test_short_words_and_labels_that_differ_by_a_plural():
    yes_no = LabelSpec(["yes", "no"])
    assert yes_no.repair("YES", "spec") == "yes" and yes_no.repair("ye", "spec") is INVALID
    assert yes_no.repair("nos", "spec") is INVALID
    assert LabelSpec(["positive", "positives"]).repair("Positive", "spec") == "positive"


@pytest.mark.parametrize("text", ["[" * 100_000, '{"a":' + "[" * 100_000 + "}"])
def test_runaway_nesting_is_invalid_not_a_crash(text):
    record = RecordSpec({"a": {"type": "any"}})
    assert record.strict(text) is INVALID
    assert record.repair(text, "spec") is INVALID and record.repair(text, "generous") is INVALID


@pytest.mark.parametrize("raw", ['{"a": NaN}', '{"a": 1e999}', '{"a": "1e999"}', '{"a": "Infinity"}'])
def test_numbers_must_be_finite(raw):
    record = RecordSpec({"a": {"type": "number"}})
    assert record.strict(raw) is INVALID and record.repair(raw, "spec") is INVALID


RECORD = {
    "fields": {
        "kind": {"type": "label", "allowed": ["road", "ship"]},
        "tags": {"type": "set", "allowed": ["red", "blue"], "synonyms": {"red": ["crimson"]}},
        "extra": {"type": "set", "allowed": ["road", "alert"], "unknown": "drop", "exclude": "kind"},
        "year": {"type": "pattern", "pattern": r"\d{4}", "nullable": True, "rewrites": [["^year ", ""]]},
        "count": {"type": "number"},
        "alert": {"type": "bool"},
    },
    "requires": [{"if": {"alert": True}, "value": "alert", "in": ["extra"], "generous_add": "extra"}],
}
GOOD = {"kind": "road", "tags": [], "extra": [], "year": None, "count": 1, "alert": False}


@pytest.mark.parametrize("change, field, spec, generous", [
    ({"kind": "Roads"}, "kind", "road", "road"),
    ({"kind": "plane"}, "kind", INVALID, INVALID),
    ({"tags": ["Crimson", "red"]}, "tags", ["red"], ["red"]),
    ({"tags": ["dark blue"]}, "tags", INVALID, ["blue"]),
    ({"tags": ["green"]}, "tags", INVALID, []),
    ({"tags": "red"}, "tags", INVALID, INVALID),
    ({"extra": ["road", "box"]}, "extra", [], []),
    ({"year": "Year 2024"}, "year", "2024", "2024"),
    ({"year": "soon"}, "year", INVALID, None),
    ({"count": "3"}, "count", 3, 3),
    ({"count": "three"}, "count", INVALID, INVALID),
    ({"alert": "false"}, "alert", False, False),
    ({"alert": True}, "extra", INVALID, ["alert"]),
])
def test_record_repairs(change, field, spec, generous):
    record = load_spec(RECORD)
    raw = json.dumps({**GOOD, **change})
    assert record.strict(raw) is INVALID
    for mode, want in (("spec", spec), ("generous", generous)):
        got = record.repair(raw, mode)
        assert got is INVALID if want is INVALID else got[field] == want


def test_prose_missing_and_extra_fields():
    record = load_spec(RECORD)
    fenced = f"Sure!\n```json\n{json.dumps(GOOD)}\n```"
    assert record.strict(fenced) is INVALID and record.repair(fenced, "spec") == GOOD
    partial = {"kind": "road", "count": 1, "note": "x"}
    assert record.repair(partial, "spec") is INVALID and record.repair(partial, "generous") == GOOD
    assert record.repair("no json", "generous") is INVALID


def test_valid_answers_never_change():
    record = load_spec(RECORD)
    valid = {**GOOD, "tags": ["blue", "red"]}
    assert all(record.repair(json.dumps(valid), m) == valid for m in ("spec", "generous"))


@pytest.mark.parametrize("bad", [
    {},
    {"labels": ["a"], "label": []},
    {"labels": []},
    {"labels": ["a", "b"], "synonyms": {"a": ["x"], "b": ["X"]}},
    {"labels": ["a"], "synonyms": {"c": ["x"]}},
    {"fields": {"a": {"type": "colour"}}},
    {"fields": {"a": {"type": "bool", "alowed": []}}},
    {"fields": {"a": {"type": "bool"}}, "requires": [{"if": {"b": True}, "value": 1, "in": ["a"]}]},
])
def test_bad_specs(bad):
    with pytest.raises(ValueError):
        load_spec(bad)
    with pytest.raises(ValueError):
        RecordSpec({})


def test_scorers():
    assert exact_match("a ", "a") and not exact_match("1", 1) and not exact_match(True, 1)
    assert not exact_match([1, 2], [2, 1])
    score = json_match()
    assert score({"a": [1, 2]}, {"a": [2, 1]}) and not score({"a": [1, 1]}, {"a": [1, 2]})
    assert not score({"a": 1}, {"a": 1, "b": 2}) and not score({"a": True}, {"a": 1}) and not score({"a": 1}, "x")
    assert json_match(["a"])({"a": 1, "b": 1}, {"a": 1, "b": 2})
