import json
import subprocess
import sys

import pytest

from formatgap.cli import main


@pytest.fixture
def files(tmp_path):
    gold = [{"id": i, "label": "yes" if i % 2 else "no", "topic": "a" if i < 20 else "b"} for i in range(40)]
    runs = {"gold": gold,
            "base": [{"id": r["id"], "output": r["label"] if r["id"] < 10 else r["label"].upper()} for r in gold],
            "tuned": [{"id": r["id"], "output": r["label"]} for r in gold]}
    for name, rows in runs.items():
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def args(files, *extra):
    return ["run", *(a for n in ("base", "tuned", "gold") for a in (f"--{n}", str(files / f"{n}.jsonl"))), *extra]


def test_freeze_then_run(files, capsys):
    assert main(["freeze", str(files / "gold.jsonl")]) == 0
    out = {k: files / k for k in ("out.md", "out.json", "card.md", "items.jsonl")}
    assert main(args(files, "--slice", "topic", "--out", str(out["out.md"]), "--json", str(out["out.json"]),
                     "--card", str(out["card.md"]), "--items", str(out["items.jsonl"]))) == 0
    assert "## Slices" in out["out.md"].read_text() and "Format or task" in out["card.md"].read_text()
    numbers = json.loads(out["out.json"].read_text())
    assert numbers["overall"]["spec"]["format_share"]["value"] == 1 and "items" not in numbers
    assert len(out["items.jsonl"].read_text().splitlines()) == 40
    (files / "gold.jsonl").write_text('{"id": 1, "label": "x"}\n')
    assert main(args(files)) == 2
    assert "changed after it was frozen" in capsys.readouterr().err


def test_callable_repair_from_the_current_folder(files, capsys, monkeypatch):
    (files / "my_repairs.py").write_text("def lower(output):\n    return output.lower()\n")
    monkeypatch.chdir(files)
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert main(args(files, "--repair", "spec,my_repairs:lower")) == 0
    assert "| my_repairs:lower | 40 |" in capsys.readouterr().out


@pytest.mark.parametrize("extra", [["--repair", "nope"], ["--slice", "nope"], ["--spec", "nope.json"],
                                   ["--repair", "nope:nope"], ["--n-boot", "0"], ["--repair", ","]])
def test_user_errors_are_one_line(files, capsys, extra):
    assert main(args(files, *extra)) == 2
    assert capsys.readouterr().err.splitlines()[-1].startswith("formatgap: error:")


def test_module_entry_point():
    done = subprocess.run([sys.executable, "-m", "formatgap.cli", "--help"], capture_output=True, text=True)
    assert done.returncode == 0 and "freeze" in done.stdout
