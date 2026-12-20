"""Rules that forgive output format without doing the task.

A spec lists what a valid answer looks like. It gives three readings of one model output:

  strict    the output as written; INVALID when it breaks the spec
  spec      rewritten by what the spec says (letter case, listed synonyms, listed rewrites, JSON inside prose)
  generous  also guesses: a label named anywhere in the text, missing fields filled, unknown values dropped

An answer that is already valid is never changed. No rule can look at the gold label: repairs do not get it.
"""

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODES = ("spec", "generous")
FIELD_TYPES = ("label", "set", "pattern", "bool", "number", "any")
FIELD_KEYS = {"type", "allowed", "synonyms", "unknown", "exclude", "nullable", "pattern", "rewrites",
              "generous_rewrites"}


class _Invalid:
    def __repr__(self) -> str:
        return "INVALID"

    def __bool__(self) -> bool:
        return False


INVALID = _Invalid()
Repair = Callable[[Any], Any]


def parse_json(text: str) -> Any:
    """The JSON value in the text, or INVALID. Runaway nesting such as "[[[[..." is invalid too."""
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return INVALID


def normalize(text: Any) -> str:
    """Letter case, punctuation and plural endings removed. Used on both sides of every lookup.

    Words of up to three letters keep their "s", so that "yes" and "ye" stay apart."""
    words = re.findall(r"[^\W_]+", str(text).casefold())
    return " ".join(
        w if len(w) < 4 else w[:-3] + "y" if w.endswith("ies") else w[:-1] if w.endswith("s") else w for w in words
    )


class Vocabulary:
    """Allowed labels plus synonyms ({label: [terms]})."""

    def __init__(self, allowed: Iterable[str], synonyms: Mapping[str, Iterable[str]] | None = None):
        self.allowed = tuple(allowed)
        if not self.allowed or not all(isinstance(a, str) for a in self.allowed):
            raise ValueError("allowed must be a non-empty list of strings")
        if len(set(self.allowed)) != len(self.allowed):
            raise ValueError("allowed has duplicates")
        self.terms: dict[str, str] = {}
        clashes = set()
        for label in self.allowed:  # labels such as "C" and "C++" share a key, which then means neither
            if self.terms.setdefault(normalize(label), label) != label:
                clashes.add(normalize(label))
        for key in clashes | {""}:
            self.terms.pop(key, None)
        for label, terms in (synonyms or {}).items():
            if label not in self.allowed:
                raise ValueError(f"synonyms given for {label!r}, which is not allowed")
            for term in terms:
                key = normalize(term)
                if not key or key in clashes or self.terms.setdefault(key, label) != label:
                    raise ValueError(f"synonym {term!r} of {label!r} is empty or already means something else")
        longest_first = sorted(self.terms, key=len, reverse=True)
        self._search = re.compile(rf"\b(?:{'|'.join(map(re.escape, longest_first))})\b") if longest_first else None

    def lookup(self, value: Any) -> str | None:
        """The label that the whole text stands for."""
        if not isinstance(value, str):
            return None
        value = value.strip()
        if value in self.allowed:
            return value
        same_letters = [a for a in self.allowed if a.casefold() == value.casefold()]
        return same_letters[0] if len(same_letters) == 1 else self.terms.get(normalize(value))

    def mentions(self, value: Any) -> list[str]:
        """Every label named somewhere in the text. The longest term wins where two overlap."""
        if not isinstance(value, str) or self._search is None:
            return []
        found = {self.terms[m] for m in self._search.findall(normalize(value))}
        return [a for a in self.allowed if a in found]

    def one(self, value: Any, generous: bool) -> Any:
        label = self.lookup(value)
        if label is None and generous:
            found = self.mentions(value)
            label = found[0] if len(found) == 1 else None
        return INVALID if label is None else label


@dataclass
class LabelSpec:
    """The answer is one label out of a fixed list, as plain text."""

    labels: Iterable[str]
    synonyms: Mapping[str, Iterable[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._vocabulary = Vocabulary(self.labels, self.synonyms)

    def strict(self, output: Any) -> Any:
        text = output.strip() if isinstance(output, str) else None
        return text if text in self._vocabulary.allowed else INVALID

    def repair(self, output: Any, mode: str) -> Any:
        return self._vocabulary.one(output, _generous(mode))


class RecordSpec:
    """The answer is one JSON object with fixed fields. See "Writing a spec" in the README."""

    def __init__(self, fields: Mapping[str, Mapping[str, Any]], requires: Iterable[Mapping[str, Any]] = ()):
        self.fields = {name: dict(rule) for name, rule in fields.items()}
        self.requires = [dict(r) for r in requires]
        self._vocabularies: dict[str, Vocabulary] = {}
        if not self.fields:
            raise ValueError("a record spec needs at least one field")
        for name, rule in self.fields.items():
            self._check_field(name, rule)
        for r in self.requires:
            if set(r) - {"if", "value", "in", "generous_add"} or not {"if", "value", "in"} <= set(r):
                raise ValueError("a requires rule needs 'if', 'value' and 'in', and may have 'generous_add'")
            named = {*r["if"], *r["in"], *([r["generous_add"]] if "generous_add" in r else [])}
            if named - set(self.fields):
                raise ValueError(f"requires rule names unknown fields {sorted(named - set(self.fields))}")
            if "generous_add" in r and self.fields[r["generous_add"]]["type"] != "set":
                raise ValueError("generous_add must name a set field")

    def _check_field(self, name: str, rule: dict[str, Any]) -> None:
        if rule.get("type") not in FIELD_TYPES:
            raise ValueError(f"field {name!r}: type must be one of {FIELD_TYPES}")
        if set(rule) - FIELD_KEYS:
            raise ValueError(f"field {name!r}: unknown keys {sorted(set(rule) - FIELD_KEYS)}")
        if rule.get("unknown", "invalid") not in ("invalid", "drop"):
            raise ValueError(f"field {name!r}: unknown must be 'invalid' or 'drop'")
        if "exclude" in rule and rule["exclude"] not in self.fields:
            raise ValueError(f"field {name!r}: exclude names an unknown field")
        if rule["type"] in ("label", "set"):
            self._vocabularies[name] = Vocabulary(rule.get("allowed", ()), rule.get("synonyms"))
        if rule["type"] == "pattern":
            rule["pattern"] = re.compile(rule["pattern"])
            for key in ("rewrites", "generous_rewrites"):
                rule[key] = [(re.compile(p, re.IGNORECASE), new) for p, new in rule.get(key, ())]

    def strict(self, output: Any) -> Any:
        obj = parse_json(output) if isinstance(output, str) else output
        return obj if self.is_valid(obj) else INVALID

    def is_valid(self, obj: Any) -> bool:
        if not isinstance(obj, dict) or set(obj) != set(self.fields):
            return False
        return all(self._field_valid(n, obj) for n in self.fields) and all(
            self._satisfied(r, obj) for r in self.requires
        )

    def _field_valid(self, name: str, obj: dict[str, Any]) -> bool:
        rule, value = self.fields[name], obj[name]
        if value is None and rule.get("nullable"):
            return True
        match rule["type"]:
            case "label":
                return isinstance(value, str) and value in rule["allowed"]
            case "set":
                if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                    return False
                repeated = len(set(value)) != len(value) or obj.get(rule.get("exclude")) in value
                return not repeated and set(value) <= set(rule["allowed"])
            case "pattern":
                return isinstance(value, str) and rule["pattern"].fullmatch(value) is not None
            case "bool":
                return isinstance(value, bool)
            case "number":
                return type(value) is int or (isinstance(value, float) and math.isfinite(value))
        return True

    @staticmethod
    def _satisfied(rule: dict[str, Any], obj: dict[str, Any]) -> bool:
        if any(obj[k] != v for k, v in rule["if"].items()):
            return True
        return any(rule["value"] in v if isinstance(v := obj[f], list) else v == rule["value"] for f in rule["in"])

    def repair(self, output: Any, mode: str) -> Any:
        generous = _generous(mode)
        valid = self.strict(output)
        if valid is not INVALID:
            return valid
        obj = _find_object(output)
        if obj is None:
            return INVALID
        if generous:
            obj = {**{n: d for n in self.fields if (d := self._default(n)) is not INVALID}, **obj}
            obj = {n: v for n, v in obj.items() if n in self.fields}
        if set(obj) != set(self.fields):
            return INVALID
        fixed = {n: self._repair_field(n, obj[n], generous) for n in self.fields}
        if any(v is INVALID for v in fixed.values()):
            return INVALID
        for name, rule in self.fields.items():
            if rule["type"] == "set" and "exclude" in rule and fixed[name]:
                fixed[name] = [v for v in fixed[name] if v != fixed[rule["exclude"]]]
        for r in self.requires if generous else ():
            if "generous_add" in r and not self._satisfied(r, fixed):
                fixed[r["generous_add"]] = [*(fixed[r["generous_add"]] or []), r["value"]]
        return fixed if self.is_valid(fixed) else INVALID

    def _default(self, name: str) -> Any:
        rule = self.fields[name]
        if rule.get("nullable"):
            return None
        return {"set": [], "bool": False}.get(rule["type"], INVALID)

    def _repair_field(self, name: str, value: Any, generous: bool) -> Any:
        rule = self.fields[name]
        if value is None and rule.get("nullable"):
            return None
        match rule["type"]:
            case "label":
                fixed = self._vocabularies[name].one(value, generous)
            case "set":
                fixed = self._repair_set(name, value, generous)
            case "pattern":
                fixed = self._repair_pattern(rule, value, generous)
            case "bool" if isinstance(value, str):
                fixed = {"true": True, "false": False}.get(value.strip().lower(), INVALID)
            case "number" if isinstance(value, str):
                fixed = _number(value)
            case _:
                fixed = value
        return None if fixed is INVALID and generous and rule.get("nullable") else fixed

    def _repair_set(self, name: str, values: Any, generous: bool) -> Any:
        if not isinstance(values, list):
            return INVALID
        vocabulary, found = self._vocabularies[name], set()
        for v in values:
            label = vocabulary.lookup(v)
            if label is not None:
                found.add(label)
            elif generous:
                found.update(vocabulary.mentions(v))
            elif self.fields[name].get("unknown") != "drop":
                return INVALID
        return [a for a in vocabulary.allowed if a in found]

    @staticmethod
    def _repair_pattern(rule: dict[str, Any], value: Any, generous: bool) -> Any:
        if not isinstance(value, str):
            return INVALID
        if rule["pattern"].fullmatch(value):
            return value
        value = value.strip()
        for pattern, new in rule["rewrites"] + (rule["generous_rewrites"] if generous else []):
            value = pattern.sub(new, value)
        return value if rule["pattern"].fullmatch(value) else INVALID


Spec = LabelSpec | RecordSpec


def load_spec(source: str | Path | Mapping[str, Any]) -> Spec:
    """A spec from a JSON file or a dict: {"labels": [...]} or {"fields": {...}}, plus the optional keys."""
    data = source if isinstance(source, Mapping) else json.loads(Path(source).read_text(encoding="utf-8"))
    for key, kind, optional in (("labels", LabelSpec, "synonyms"), ("fields", RecordSpec, "requires")):
        if isinstance(data, Mapping) and key in data:
            if set(data) - {key, optional}:
                raise ValueError(f"unknown spec keys {sorted(set(data) - {key, optional})}")
            return kind(**data)
    raise ValueError("a spec needs 'labels' (plain text answers) or 'fields' (JSON answers)")


def _generous(mode: str) -> bool:
    if mode not in MODES:
        raise ValueError(f"unknown repair mode {mode!r}, expected one of {MODES}")
    return mode == "generous"


def _find_object(output: Any) -> dict[str, Any] | None:
    """The JSON object in the output, with any text or code fence around it ignored."""
    if isinstance(output, str):
        output = parse_json(output[output.find("{") : output.rfind("}") + 1])
    return output if isinstance(output, dict) else None


def _number(text: str) -> Any:
    try:
        return int(text) if re.fullmatch(r"\s*[-+]?\d+\s*", text) else parse_json(text)
    except ValueError:
        return INVALID
