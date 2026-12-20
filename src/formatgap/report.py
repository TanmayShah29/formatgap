"""Render a Report as Markdown: the full tables, or a short section for a Hugging Face model card."""

from .decompose import BUCKETS, Estimate, Report, Split


def markdown(report: Report, base: str = "base", tuned: str = "tuned") -> str:
    s = report.settings
    level = f"{100 * s['level']:g}%"
    lines = [
        "# Format gap", "",
        f"{report.n} items. {base}: {_pct(report.base)}. {tuned}: {_pct(report.tuned)} (Wilson {level} intervals). "
        f"McNemar p = {_p(report.gain_p)} exact, {_p(report.gain_midp)} mid-p.", "",
        "## Where the gain comes from", "", *_table(report.overall, ["Repair"], lambda name: [name]), "",
        "Gain, format and task are in percentage points. Task is the gain that is left after the same repair on "
        "both models; format is the rest.", "",
    ]
    if report.ceiling:
        c = report.ceiling
        lines += [
            "## Ceiling", "",
            f"If all {c.invalid} invalid answers of {base} had been right, it would score {100 * c.value:.1f}%. "
            f"{tuned} is {_pts(c.tuned_minus_ceiling)} points from that bound, exact McNemar p = {_p(c.p)}.", "",
        ]
    if report.slices:
        rows = {(name, repair): split for name, by in report.slices.items() for repair, split in by.items()}
        lines += ["## Slices", "", *_table(rows, ["Slice", "Repair"], list, holm=True), ""]
        if any(split.small for split in rows.values()):
            lines += ["(small n): too few items to read much into the row.", ""]
    lines += ["## Items", "", "| Bucket | Meaning | " + " | ".join(report.buckets) + " |",
              "|---|---|" + "---|" * len(report.buckets)]
    lines += [f"| {b} | {meaning} | " + " | ".join(str(c[b]) for c in report.buckets.values()) + " |"
              for b, meaning in BUCKETS.items()]
    lines += ["", "## Notes", "", f"- Intervals: {level} paired bootstrap over items, {s['n_boot']:,} resamples, "
              f"seed {s['seed']}."]
    if any(x.dropped_resamples for x in _splits(report)):
        lines.append("- The format share is undefined in a resample without a gain. Those resamples are dropped "
                     "(counted in the table), which makes the interval of the share optimistic.")
    if s["labels_from_gold"]:
        lines.append("- No spec was given, so the allowed labels are the distinct gold labels.")
    return "\n".join(lines) + "\n"


def model_card(report: Report, base: str = "base", tuned: str = "this model") -> str:
    """A section to paste into the README.md of a fine-tuned model."""
    shares = [f"{_share(x)} ({name} repair)" for name, x in report.overall.items()]
    return "\n".join([
        "## Format or task skill?", "",
        f"On {report.n} held-out items, {tuned} scores {_pct(report.tuned)} and {base} scores {_pct(report.base)}. "
        f"Share of the gain that is only output format: {', '.join(shares)}.", "",
        "| Repair | " + f"{base}, repaired | {tuned}, repaired | Format part (points) | Task part (points) |",
        "|---|---|---|---|---|",
        *(f"| {name} | {100 * x.base_repaired:.1f}% | {100 * x.tuned_repaired:.1f}% | {_pts(x.format)} | "
          f"{_pts(x.task)} |" for name, x in report.overall.items()),
        "", "Both models got the same repair. Measured with formatgap.", "",
    ])


def _splits(report: Report) -> list[Split]:
    return [*report.overall.values(), *(x for by in report.slices.values() for x in by.values())]


def _table(rows, heads, label, holm=False) -> list[str]:
    heads = [*heads, "n", "Base %", "Tuned %", "Base repaired %", "Tuned repaired %", "Gain", "Format", "Task",
             "Format share", "Task p", *(["Holm p"] if holm else [])]
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for key, x in rows.items():
        scores = (f"{100 * v:.1f}" for v in (x.base, x.tuned, x.base_repaired, x.tuned_repaired))
        first, *rest = (_escape(c) for c in label(key))
        cells = [first + (" (small n)" if x.small else ""), *rest, str(x.n), *scores, _pts(x.gain), _pts(x.format),
                 _pts(x.task), _share(x), _p(x.task_p), *([_p(x.task_p_holm)] if holm else [])]
        out.append("| " + " | ".join(cells) + " |")
    return out


def _pct(e: Estimate) -> str:
    return f"{100 * e.value:.1f}% [{100 * e.ci[0]:.1f}, {100 * e.ci[1]:.1f}]"


def _pts(e: Estimate) -> str:
    return f"{100 * e.value:+.1f} [{100 * e.ci[0]:.1f}, {100 * e.ci[1]:.1f}]"


def _share(x: Split) -> str:
    e = x.format_share
    if e.value is None:
        return "undefined (no gain)"
    ci = f" [{100 * e.ci[0]:.0f}, {100 * e.ci[1]:.0f}]" if e.ci else ""
    return f"{100 * e.value:.0f}%{ci}" + (f", {x.dropped_resamples} dropped" if x.dropped_resamples else "")


def _p(p: float) -> str:
    return f"{p:.2g}"


def _escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
