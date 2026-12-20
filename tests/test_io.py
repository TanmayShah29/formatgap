import json

import pytest

from formatgap import DataError, align, freeze, load_jsonl, load_outputs, verify


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_freeze_verify_and_tamper(tmp_path):
    test = write(tmp_path / "test.jsonl", [{"id": 1, "label": "a"}])
    with pytest.raises(DataError, match="not frozen"):
        verify(test)
    record = freeze(test)
    assert record["rows"] == 1 and verify(test) == record["sha256"]
    write(test, [{"id": 1, "label": "b"}])
    with pytest.raises(DataError, match="changed"):
        verify(test)
    with pytest.raises(DataError, match="force"):
        freeze(test)
    freeze(test, force=True)
    verify(test)


@pytest.mark.parametrize("text, message", [
    ("", "no rows"),
    ("{bad\n", "not valid JSON"),
    ('{"x": 1}\n', "'id' field"),
    ('{"id": 1}\n{"id": "1"}\n', "twice"),
])
def test_bad_files(tmp_path, text, message):
    path = tmp_path / "x.jsonl"
    path.write_text(text)
    with pytest.raises(DataError, match=message):
        load_jsonl(path)


def test_output_field(tmp_path):
    both = write(tmp_path / "r.jsonl", [{"id": 1, "output": "a", "raw": "b"}])
    with pytest.raises(DataError, match="name it"):
        load_outputs(both)
    assert load_outputs(both, "raw") == {"1": "b"}
    with pytest.raises(DataError, match="no 'x' field"):
        load_outputs(both, "x")


def test_align_refuses_other_ids():
    assert align({"a": 1, "b": 2}, base={"b": 0, "a": 0}) == ["a", "b"]
    with pytest.raises(DataError, match="tuned run.*1 ids missing, 1 unknown"):
        align({"a": 1, "b": 2}, tuned={"a": 0, "c": 0})
