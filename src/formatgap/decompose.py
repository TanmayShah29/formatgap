"""Split a fine-tune's gain over its base into a format part and a task part.

  G    = tuned - base, both scored as written
  G_r  = tuned - base, both scored after the same repair     -> the task part
  G - G_r, what disappears once format is forgiven           -> the format part
  (G - G_r) / G                                              -> the format share
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from . import stats
from .io import DataError, align
from .repair import INVALID, MODES, LabelSpec, Repair, Spec, parse_json
from .scorers import Scorer, exact_match, json_match

SMALL_N = 15
BUCKETS = {
    "both_right": "right before and after tuning",
    "format_gain": "tuning made it right, and repairing the base does too",
    "task_gain": "tuning made it right, and repairing the base does not",
    "format_loss": "tuning made it wrong, but only in format",
    "task_loss": "tuning made it wrong, and repair does not help",
    "both_wrong": "wrong before and after tuning",
}


@dataclass(frozen=True)
class Estimate:
    """A value with its confidence interval. Both are None where the value is undefined."""

    value: float | None
    ci: tuple[float, float] | None


@dataclass(frozen=True)
class Split:
    """The gain and its two parts on one group of items. All but the p-values are fractions, not percent."""

    n: int
    base: float
    tuned: float
    base_repaired: float
    tuned_repaired: float
    gain: Estimate
    format: Estimate
    task: Estimate
    format_share: Estimate
    dropped_resamples: int  # resamples without a gain, where the share is undefined
    task_p: float  # exact McNemar, repaired base vs repaired tuned
    task_p_holm: float | None = None  # adjusted over the slices
    small: bool = False


@dataclass(frozen=True)
class Ceiling:
    """The base model if every invalid answer had been right, compared with the tuned model."""

    value: float
    invalid: int
    tuned_minus_ceiling: Estimate
    p: float


@dataclass(frozen=True)
class Report:
    n: int
    base: Estimate  # Wilson intervals
    tuned: Estimate
    gain_p: float
    gain_midp: float
    overall: dict[str, Split]  # by repair name
    slices: dict[str, dict[str, Split]]  # by slice, then repair name
    ceiling: Ceiling | None  # None without a spec: validity is then unknown
    buckets: dict[str, dict[str, int]]  # by repair name, then bucket
    settings: dict[str, Any]
    items: list[dict[str, Any]] = field(repr=False, default_factory=list)

    def to_dict(self, items: bool = False) -> dict[str, Any]:
        out = asdict(self)
        if not items:
            del out["items"]
        return out


def split_gain(base, tuned, base_repaired, tuned_repaired, n_boot=stats.N_BOOT, seed=stats.SEED,
               level=stats.LEVEL) -> Split:
    """The split for four right/wrong vectors over the same items."""
    b, t, br, tr = (np.asarray(v, dtype=float) for v in (base, tuned, base_repaired, tuned_repaired))
    if not len(b) or len({len(b), len(t), len(br), len(tr)}) != 1:
        raise ValueError("expected four non-empty vectors of the same length")
    gain, task = t - b, tr - br
    draws = stats.resampled_means(np.column_stack([gain, gain - task, task]), n_boot, seed)
    defined = draws[draws[:, 0] > 1e-12]
    parts = [Estimate(float(v.mean()), stats.percentile_ci(d, level))
             for v, d in zip((gain, gain - task, task), draws.T, strict=True)]
    share = Estimate(None, None)
    if gain.sum() > 0:
        ci = stats.percentile_ci(defined[:, 1] / defined[:, 0], level) if len(defined) else None
        share = Estimate(float((gain - task).sum() / gain.sum()), ci)
    return Split(len(b), float(b.mean()), float(t.mean()), float(br.mean()), float(tr.mean()), *parts, share,
                 n_boot - len(defined), stats.mcnemar_exact(br, tr), small=len(b) < SMALL_N)


def bucket(base: bool, tuned: bool, base_repaired: bool, tuned_repaired: bool) -> str:
    if base == tuned:
        return "both_right" if base else "both_wrong"
    if tuned:
        return "format_gain" if base_repaired else "task_gain"
    return "format_loss" if tuned_repaired else "task_loss"


def decompose(
    gold: Mapping[str, Any],
    base: Mapping[str, Any],
    tuned: Mapping[str, Any],
    repairs: Sequence[str] | Mapping[str, str | Repair] = MODES,
    spec: Spec | None = None,
    scorer: Scorer | None = None,
    slices: Mapping[str, Any] | None = None,
    n_boot: int = stats.N_BOOT,
    seed: int = stats.SEED,
    level: float = stats.LEVEL,
) -> Report:
    """Compare two runs on the same items. `gold`, `base`, `tuned` and `slices` are keyed by item id.

    repairs  built-in modes by name ("spec", "generous"), or {name: callable}. A callable gets one model output
             and returns the answer it stands for, or None if it cannot tell. It never sees the gold label.
    spec     what a valid answer looks like. Plain text labels default to the set of gold labels.
    scorer   (gold, prediction) -> bool. Default: all JSON fields for objects, exact match for the rest.
    slices   {id: name or list of names}
    """
    ids = align(gold, base=base, tuned=tuned)
    if not ids:
        raise DataError("the test set is empty")
    inferred = False
    chosen = dict(repairs) if isinstance(repairs, Mapping) else {r: r for r in repairs}
    if not chosen:
        raise ValueError("at least one repair is needed")
    if spec is None and any(isinstance(r, str) for r in chosen.values()):
        if not all(isinstance(g, str) for g in gold.values()):
            raise DataError("the built-in repairs need a spec when the gold labels are not plain text")
        spec, inferred = LabelSpec(sorted({g.strip() for g in gold.values()})), True
    if spec is not None:
        bad = [i for i in ids if spec.strict(gold[i]) is INVALID]
        if bad:
            raise DataError(f"{len(bad)} gold labels break the spec, first: {bad[0]!r}")
    scorer = scorer or (json_match() if isinstance(gold[ids[0]], dict) else exact_match)

    def read(output: Any) -> Any:
        if spec is not None:
            return spec.strict(output)
        return _parse_like(gold[ids[0]], output)

    def correct(run: Mapping[str, Any], how: Callable[[Any], Any]) -> np.ndarray:
        answers = ((i, how(run[i])) for i in ids)
        return np.array([a is not None and a is not INVALID and bool(scorer(gold[i], a)) for i, a in answers])

    strict_b, strict_t = correct(base, read), correct(tuned, read)
    fixed = {}
    for name, how in chosen.items():
        rule = (lambda out, mode=how: spec.repair(out, mode)) if isinstance(how, str) else how
        fixed[name] = correct(base, rule), correct(tuned, rule)

    def split(mask: np.ndarray, name: str) -> Split:
        vectors = (strict_b, strict_t, *fixed[name])
        return split_gain(*(v[mask] for v in vectors), n_boot, seed, level)

    everything = np.ones(len(ids), dtype=bool)
    by_slice = {s: {name: split(mask, name) for name in chosen} for s, mask in _masks(ids, slices).items()}
    labels = {name: [bucket(*row) for row in zip(strict_b, strict_t, *fixed[name], strict=True)] for name in chosen}
    return Report(
        n=len(ids),
        base=Estimate(float(strict_b.mean()), stats.wilson(strict_b, level)),
        tuned=Estimate(float(strict_t.mean()), stats.wilson(strict_t, level)),
        gain_p=stats.mcnemar_exact(strict_b, strict_t),
        gain_midp=stats.mcnemar_midp(strict_b, strict_t),
        overall={name: split(everything, name) for name in chosen},
        slices=_holm(by_slice, list(chosen)),
        ceiling=None if spec is None else _ceiling(
            strict_b, np.array([read(base[i]) is INVALID for i in ids]), strict_t, n_boot, seed, level),
        buckets={name: {b: Counter(found)[b] for b in BUCKETS} for name, found in labels.items()},
        settings={"n_boot": n_boot, "seed": seed, "level": level, "labels_from_gold": inferred},
        items=[{"id": i, "base": bool(strict_b[k]), "tuned": bool(strict_t[k]),
                "bucket": {name: labels[name][k] for name in chosen}} for k, i in enumerate(ids)],
    )


def _parse_like(example: Any, output: Any) -> Any:
    """Without a spec: the output itself for text labels, otherwise the JSON value that it spells."""
    if isinstance(example, str) or not isinstance(output, str):
        return output
    return parse_json(output)


def _masks(ids: list[str], slices: Mapping[str, Any] | None) -> dict[str, np.ndarray]:
    """One mask per slice name, in order of first appearance. An item can be in several slices, or none."""
    if slices is None:
        return {}
    absent = [i for i in ids if i not in slices]
    if absent:
        raise DataError(f"{len(absent)} items have no slice entry, first: {absent[0]!r}")
    member = [[str(s) for s in v] if isinstance(v := slices[i], (list, tuple)) else [] if v is None else [str(v)]
              for i in ids]
    names = dict.fromkeys(s for m in member for s in m)
    return {s: np.array([s in m for m in member]) for s in names}


def _holm(slices: dict[str, dict[str, Split]], repairs: list[str]) -> dict[str, dict[str, Split]]:
    for name in repairs if slices else ():
        adjusted = stats.holm([by[name].task_p for by in slices.values()])
        for by, p in zip(slices.values(), adjusted, strict=True):
            by[name] = replace(by[name], task_p_holm=p)
    return slices


def _ceiling(base, invalid, tuned, n_boot, seed, level) -> Ceiling:
    best = base | invalid
    diff = Estimate(*stats.paired_bootstrap(best, tuned, n_boot, seed, level))
    return Ceiling(float(best.mean()), int(invalid.sum()), diff, stats.mcnemar_exact(best, tuned))
