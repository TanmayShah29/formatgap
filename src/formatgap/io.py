"""Read JSONL runs, line them up by item id, and freeze the test set with a SHA-256 manifest."""

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

OUTPUT_FIELDS = ("output", "raw", "prediction", "text")


class DataError(ValueError):
    """The input files cannot be compared as they are."""


def load_jsonl(path: str | Path, id_field: str = "id") -> dict[str, dict[str, Any]]:
    """Rows keyed by id, in file order. Missing or repeated ids are errors."""
    rows: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise DataError(f"{path}:{number}: not valid JSON ({exc})") from None
            if not isinstance(row, dict) or id_field not in row:
                raise DataError(f"{path}:{number}: expected an object with an {id_field!r} field")
            key = str(row[id_field])
            if key in rows:
                raise DataError(f"{path}:{number}: id {key!r} appears twice")
            rows[key] = row
    if not rows:
        raise DataError(f"{path}: no rows")
    return rows


def pick_field(rows: Mapping[str, dict], field: str | None, candidates: Iterable[str], what: str) -> str:
    """The requested field, or the only candidate that every row has. Every row must have it."""
    if field is None:
        present = [c for c in candidates if all(c in r for r in rows.values())]
        if len(present) != 1:
            found = f"found {present}" if present else f"none of {list(candidates)} is in every row"
            raise DataError(f"cannot tell which field holds the {what}: {found}; name it explicitly")
        return present[0]
    missing = [i for i, r in rows.items() if field not in r]
    if missing:
        raise DataError(f"{len(missing)} rows have no {field!r} field, first: {missing[0]!r}")
    return field


def load_outputs(path: str | Path, field: str | None = None, id_field: str = "id") -> dict[str, Any]:
    """{id: model output} from a run file. The output is text, or an already parsed JSON value."""
    rows = load_jsonl(path, id_field)
    field = pick_field(rows, field, OUTPUT_FIELDS, f"model output in {path}")
    return {i: r[field] for i, r in rows.items()}


def align(gold: Mapping[str, Any], **runs: Mapping[str, Any]) -> list[str]:
    """The shared item order (that of `gold`). Refuses runs whose ids are not exactly the gold ids."""
    for name, run in runs.items():
        missing, extra = [i for i in gold if i not in run], [i for i in run if i not in gold]
        if missing or extra:
            examples = ", ".join(map(repr, (missing + extra)[:3]))
            raise DataError(
                f"{name} run does not match the test set: {len(missing)} ids missing, "
                f"{len(extra)} unknown (e.g. {examples})"
            )
    return list(gold)


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_path(path: str | Path) -> Path:
    return Path(f"{path}.manifest.json")


def freeze(path: str | Path, manifest: str | Path | None = None, force: bool = False) -> dict[str, Any]:
    """Record the file's hash. A manifest for different content is only replaced with `force`."""
    target = Path(manifest) if manifest else manifest_path(path)
    record = {"file": Path(path).name, "sha256": sha256(path), "rows": len(load_jsonl(path))}
    if target.exists() and not force and _read_manifest(target)["sha256"] != record["sha256"]:
        raise DataError(f"{target} already freezes different content; pass force to replace it")
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def verify(path: str | Path, manifest: str | Path | None = None) -> str:
    """The file's hash, after checking that it still matches its manifest."""
    target = Path(manifest) if manifest else manifest_path(path)
    if not target.exists():
        raise DataError(f"{path} is not frozen: {target} does not exist")
    digest = sha256(path)
    if _read_manifest(target)["sha256"] != digest:
        raise DataError(f"{path} changed after it was frozen (see {target})")
    return digest


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        record = None
    if not isinstance(record, dict) or "sha256" not in record:
        raise DataError(f"{path} is not a formatgap manifest")
    return record
