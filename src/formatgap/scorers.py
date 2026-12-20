"""Scorers: callables (gold, prediction) -> bool. Any callable of that shape works in their place."""

from collections.abc import Callable, Iterable
from typing import Any

Scorer = Callable[[Any, Any], bool]


def same(a: Any, b: Any, unordered: bool = True) -> bool:
    """JSON equality that keeps true apart from 1, and by default ignores the order of lists."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], unordered) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        if not unordered:
            return all(same(x, y, False) for x, y in zip(a, b, strict=True))
        rest = list(b)
        for x in a:
            k = next((k for k, y in enumerate(rest) if same(x, y)), None)
            if k is None:
                return False
            rest.pop(k)
        return True
    return a == b


def exact_match(gold: Any, pred: Any) -> bool:
    """Equal text after trimming the ends; anything that is not text is compared as JSON, in order."""
    if isinstance(gold, str) and isinstance(pred, str):
        return gold.strip() == pred.strip()
    return same(gold, pred, unordered=False)


def json_match(fields: Iterable[str] | None = None, unordered: bool = True) -> Scorer:
    """A scorer that is right when every field matches. By default: all gold fields, and no extra ones."""
    wanted = None if fields is None else tuple(fields)
    if wanted == ():
        raise ValueError("json_match needs at least one field")

    def score(gold: Any, pred: Any) -> bool:
        if not isinstance(gold, dict) or not isinstance(pred, dict):
            return False
        if wanted is None:
            return same(gold, pred, unordered)
        return all(f in gold and f in pred and same(gold[f], pred[f], unordered) for f in wanted)

    return score
