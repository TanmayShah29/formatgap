"""Command line: `formatgap freeze` and `formatgap run`."""

import argparse
import importlib
import json
import sys
from pathlib import Path

from . import io, stats
from .decompose import decompose
from .repair import MODES, load_spec
from .report import markdown, model_card
from .scorers import exact_match, json_match

GOLD_FIELDS = ("label", "gold", "answer", "target")


def load_callable(name: str):
    """The function behind "module:function". The current folder is searched too."""
    module, _, attribute = name.partition(":")
    if not module or not attribute:
        raise ValueError(f"{name!r} is neither built in nor of the form module:function")
    if "" not in sys.path and str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    function = getattr(importlib.import_module(module), attribute, None)
    if not callable(function):
        raise ValueError(f"{module} has no function {attribute!r}")
    return function


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="formatgap", description="Is a fine-tune's gain format or task skill?")
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze", help="record the SHA-256 of a test set")
    f.add_argument("test", help="JSONL test set")
    f.add_argument("--manifest", help="default: <test>.manifest.json")
    f.add_argument("--force", action="store_true", help="replace a manifest for different content")
    r = sub.add_parser("run", help="split the gain of a tuned model over its base")
    r.add_argument("--base", required=True, help="JSONL outputs of the base model")
    r.add_argument("--tuned", required=True, help="JSONL outputs of the tuned model")
    r.add_argument("--gold", required=True, help="JSONL test set")
    r.add_argument("--repair", default=",".join(MODES), help="comma separated: spec, generous, module:function")
    r.add_argument("--spec", help="JSON file that describes a valid answer")
    r.add_argument("--slice", metavar="FIELD", help="gold field with a slice name or a list of them")
    r.add_argument("--scorer", help="exact, json or module:function")
    r.add_argument("--output-field", help="field with the model output")
    r.add_argument("--gold-field", help="field with the gold label")
    r.add_argument("--id-field", default="id")
    r.add_argument("--manifest", help="manifest to check the test set against")
    r.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    r.add_argument("--seed", type=int, default=stats.SEED)
    r.add_argument("--base-name", default="base")
    r.add_argument("--tuned-name", default="tuned")
    r.add_argument("--out", help="write the Markdown report here instead of printing it")
    r.add_argument("--json", help="write all numbers here")
    r.add_argument("--card", help="write a model card section here")
    r.add_argument("--items", help="write the bucket of every item here, as JSONL")
    return parser


def run(args: argparse.Namespace) -> None:
    if args.n_boot < 1:
        raise ValueError("--n-boot must be at least 1")
    if args.manifest or io.manifest_path(args.gold).exists():
        io.verify(args.gold, args.manifest)
    else:
        print(f"note: {args.gold} is not frozen; see `formatgap freeze`", file=sys.stderr)
    rows = io.load_jsonl(args.gold, args.id_field)
    field = io.pick_field(rows, args.gold_field, GOLD_FIELDS, "gold label")
    if args.slice:
        io.pick_field(rows, args.slice, (), "slice")
    names = [n.strip() for n in args.repair.split(",") if n.strip()]
    scorers = {None: None, "exact": exact_match, "json": json_match()}
    report = decompose(
        {i: r[field] for i, r in rows.items()},
        io.load_outputs(args.base, args.output_field, args.id_field),
        io.load_outputs(args.tuned, args.output_field, args.id_field),
        repairs={n: n if n in MODES else load_callable(n) for n in names},
        spec=load_spec(args.spec) if args.spec else None,
        scorer=scorers[args.scorer] if args.scorer in scorers else load_callable(args.scorer),
        slices={i: r[args.slice] for i, r in rows.items()} if args.slice else None,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    text = markdown(report, args.base_name, args.tuned_name)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.json:
        Path(args.json).write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    if args.card:
        Path(args.card).write_text(model_card(report, args.base_name, args.tuned_name), encoding="utf-8")
    if args.items:
        Path(args.items).write_text("".join(json.dumps(x) + "\n" for x in report.items), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "freeze":
            record = io.freeze(args.test, args.manifest, args.force)
            print(f"froze {record['file']}: {record['rows']} rows, sha256 {record['sha256']}")
        else:
            run(args)
    except (ValueError, OSError, ImportError) as exc:
        print(f"formatgap: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
