"""Tell whether a fine-tune's gain over its base model is output format or task skill."""

from .decompose import Estimate, Report, Split, decompose
from .io import DataError, align, freeze, load_jsonl, load_outputs, verify
from .repair import INVALID, LabelSpec, RecordSpec, load_spec
from .report import markdown, model_card
from .scorers import exact_match, json_match

__version__ = "0.1.0"
__all__ = [
    "INVALID",
    "DataError",
    "Estimate",
    "LabelSpec",
    "RecordSpec",
    "Report",
    "Split",
    "align",
    "decompose",
    "exact_match",
    "freeze",
    "json_match",
    "load_jsonl",
    "load_outputs",
    "load_spec",
    "markdown",
    "model_card",
    "verify",
]
