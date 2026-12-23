"""Turn finished SketchBench runs into a table, an error analysis and a figure.

    python -m evals.report sketchbench-dev results/*/                 # print
    python -m evals.report sketchbench-dev results/*/ --write         # RESULTS.md, docs/results.png, README

Only complete runs go into the published files, and only runs against a real
provider: a run against a server on this computer can be printed, not written.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

from .review import CLOSE, borderline, read_reviews
from .run_model import _fingerprint, read_raw
from .sketchbench import REL_TOL, SUITE_VERSION, VARIANTS, _ok, build_suite
from .stats import grouped_share, paired_difference, sign_test, wilson

BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
ERRORS = {
    "cut off": "reply stopped by the token limit",
    "no answer": "no final ANSWER line",
    "twin": "gave the answer of the original figure for the changed one",
    "supports swapped": "gave the reaction at A as the reaction at B, moment right",
    "moment only": "reaction right, moment wrong",
    "reaction only": "moment right, reaction wrong",
    "both": "both numbers wrong",
}


class Run:
    def __init__(self, folder: str | Path, suite: str | Path):
        self.folder, suite = Path(folder), Path(suite)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        if self.meta["suite_sha256"] != _fingerprint(suite):
            raise ValueError(f"{folder} was run on another suite")
        key = json.loads((suite / "key.json").read_text())
        m = key["meta"]
        self.name = self.meta.get("model") or self.folder.name
        self.rows = {r["id"]: r for r in read_raw(self.folder / "raw.jsonl")}
        tasks = {t.id: t for t in build_suite(m["n"], m["seed"])}
        if m["version"] != SUITE_VERSION or tasks.keys() != key["key"].keys():
            raise ValueError("the suite was built by another version of the generator")
        self.tasks = tasks
        self.right = {i: _ok(r["parsed"], key["key"][i]["answers"]) for i, r in self.rows.items()}
        # inside the tolerance, but too far off to be rounding: a person decides (see review.py)
        self.borderline = {i for i, ok in self.right.items() if ok and borderline(self.rows[i]["parsed"], tasks[i].answers)}
        self.reviews = read_reviews(self.folder, self.borderline)
        self.right |= {i: v["right"] for i, v in self.reviews.items()}
        self.complete = self.rows.keys() == tasks.keys()
        self.local = bool(re.search(r"//(localhost|127\.|\[::1\]|0\.0\.0\.0)", self.meta.get("base_url") or "//localhost"))
        # base tasks with all three variants answered or refused; the only ones that can be compared
        self.bases = [i for i, t in tasks.items() if t.variant == "original"
                      and all(i + s in self.rows for s in ("", "-p", "-d"))]

    def column(self, variant: str) -> list[bool]:
        s = {"original": "", "perturbed": "-p", "distractor": "-d"}[variant]
        return [self.right[b + s] for b in self.bases]

    def summary(self) -> dict:
        n = len(self.bases)
        cols = {v: self.column(v) for v in VARIANTS}
        out = {v: (sum(c) / n, *wilson(sum(c) / n, n)) for v, c in cols.items()}
        out["gap"] = paired_difference(cols["original"], cols["perturbed"])
        out["drop"] = paired_difference(cols["original"], cols["distractor"])
        out["overall"] = grouped_share(list(zip(*cols.values())))
        return out

    def error(self, i: str) -> str | None:
        """Why an answer is wrong, as far as the numbers tell."""
        if self.right[i]:
            return None
        r, t = self.rows[i], self.tasks[i]
        if r.get("truncated"):
            return "cut off"
        if r["parsed"] is None:
            return "no answer"
        got, want = r["parsed"], list(t.answers)
        if t.variant == "perturbed" and _ok(got, list(self.tasks[i[:-2]].answers)):
            return "twin"
        tol = CLOSE if i in self.reviews else REL_TOL
        one = lambda g, w: _ok([g], [w], tol)
        if one(got[1], want[1]):
            return "supports swapped" if one(got[0], t.reaction_a) else "reaction only"
        return "moment only" if one(got[0], want[0]) else "both"

    def errors(self) -> dict[str, int]:
        found = [e for i in self.rows if (e := self.error(i))]
        return {k: found.count(k) for k in ERRORS if k in found}


def pct(x: float) -> str:
    return f"{100 * x:.0f}"


def share(t) -> str:
    return f"{pct(t[0])} % ({pct(t[1])}–{pct(t[2])})"


def points(t) -> str:
    return f"{100 * t[0]:+.0f} ({100 * t[1]:+.0f} to {100 * t[2]:+.0f})"


def markdown(runs: list[Run]) -> str:
    runs = sorted(runs, key=lambda r: -r.summary()["overall"][0])
    m = runs[0].meta["suite_meta"]
    out = [f"SketchBench v{m['version']}, seed {m['seed']}: {m['n']} beams × 3 variants, both numbers within "
           f"±{100 * m['rel_tol']:g} %. 95 % intervals in brackets.", "",
           "| Model | Original | Perturbed | Distractor | Perturbation gap [points] | Distractor drop [points] | All |",
           "|---|---|---|---|---|---|---|"]
    for r in runs:
        s = r.summary()
        note = "" if r.complete else f" *(partial: {len(r.bases)} of {m['n']} beams)*"
        out.append(f"| {r.name}{note} | {share(s['original'])} | {share(s['perturbed'])} | {share(s['distractor'])} | "
                   f"{points(s['gap'])} | {points(s['drop'])} | {share(s['overall'])} |")

    for r in runs:
        if r.borderline:
            wrong = sum(not v["right"] for v in r.reviews.values())
            unread = len(r.borderline) - len(r.reviews)
            out += ["", f"{r.name}: {len(r.borderline)} accepted answer{'s' * (len(r.borderline) > 1)} more than "
                    f"{100 * CLOSE:g} % off, too far for rounding. Read by hand: {len(r.reviews)}, of which {wrong} wrong"
                    + (f". **Not read yet: {unread}**" if unread else "") + "."]

    kinds = [k for k in ERRORS if any(k in r.errors() for r in runs)]
    if kinds:
        out += ["", "**What went wrong** (number of answers)", "", "| | " + " | ".join(r.name for r in runs) + " |",
                "|---|" + "---:|" * len(runs)]
        out += [f"| {ERRORS[k]} | " + " | ".join(str(r.errors().get(k, 0)) for r in runs) + " |" for k in kinds]

    pairs = []
    for a, b in itertools.combinations(runs, 2):
        both = [i for i in a.bases if i in set(b.bases)]
        d = [sum(a.right[i + s] - b.right[i + s] for s in ("", "-p", "-d")) for i in both]
        p = sign_test(d)
        pairs.append(f"- {a.name} vs {b.name}: better on {sum(x > 0 for x in d)} beams, worse on {sum(x < 0 for x in d)}, "
                     + ("p < 0.001" if p < 0.001 else f"p = {p:.3f}") + ("" if p < 0.05 else " (no clear difference)"))
    if pairs:
        out += ["", "**Model against model**, beam by beam (exact sign test)", "", *pairs]

    out += ["", "**The runs**", "", "| Model | Provider | Finished | Token limit | Median output tokens | Cost |",
            "|---|---|---|---:|---:|---:|"]
    for r in runs:
        toks = sorted(x.get("tokens_out", 0) for x in r.rows.values())
        c, served = r.meta.get("cost_usd"), ", ".join(r.meta.get("served_by") or [])
        out.append(f"| {served or r.name} | {r.meta.get('provider', '—')} | {r.meta['finished'][:10]} | "
                   f"{r.meta.get('max_tokens') or '—'} | {toks[len(toks) // 2] if toks else '—'} | {'—' if c is None else f'${c:.2f}'} |")
    return "\n".join(out)


def figure(runs: list[Run], path: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = sorted(runs, key=lambda r: r.summary()["overall"][0])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 2.1 + 0.75 * len(runs)), sharey=True,
                               gridspec_kw={"width_ratios": [1.5, 1]}, constrained_layout=True)
    colours = {"original": "#1f4e79", "perturbed": "#c2410c", "distractor": "#6b7280"}
    for y, r in enumerate(runs):
        s = r.summary()
        for k, v in enumerate(VARIANTS):
            p, lo, hi = (100 * x for x in s[v])
            a.errorbar(p, y + 0.22 * (1 - k), xerr=[[p - lo], [hi - p]], fmt="os^"[k], color=colours[v], ms=7,
                       capsize=3, label=v if y == 0 else None)
        for k, (g, c) in enumerate((("gap", colours["perturbed"]), ("drop", colours["distractor"]))):
            p, lo, hi = (100 * x for x in s[g])
            b.errorbar(p, y + 0.12 - 0.24 * k, xerr=[[p - lo], [hi - p]], fmt="s^"[k], color=c, ms=7, capsize=3,
                       label=("perturbation gap", "distractor drop")[k] if y == 0 else None)
    a.set(yticks=range(len(runs)), yticklabels=[r.name for r in runs], xlim=(-2, 102), ylim=(-0.6, len(runs) - 0.4),
          xlabel="beams solved [%]", title="Accuracy")
    b.axvline(0, color="#9ca3af", lw=1)
    b.set(xlabel="points lost against the original figure", title="What a change in the figure costs")
    for ax in (a, b):
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    for ax, side in ((a, "left"), (b, "right")):
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=9, loc=f"outside lower {side}", ncols=3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def put_in_readme(text: str, readme: Path) -> None:
    s = readme.read_text()
    if s.count(BEGIN) != 1 or s.count(END) != 1:
        raise ValueError(f"{readme} needs one pair of {BEGIN} and {END}")
    head, rest = s.split(BEGIN)
    readme.write_text(f"{head}{BEGIN}\n{text}\n{END}{rest.split(END)[1]}")


def write(runs: list[Run], root: str | Path = ".") -> None:
    root = Path(root)
    for r in runs:
        if not r.complete:
            raise SystemExit(f"{r.folder}: not finished, {len(r.rows)} of {len(r.tasks)} tasks. Nothing written.")
        if r.local:
            raise SystemExit(f"{r.folder}: not run against a real provider. Nothing written.")
        if cut := r.errors().get("cut off"):
            raise SystemExit(f"{r.folder}: {cut} replies were cut off by the token limit. Run again with a higher "
                             "--max-tokens first. Nothing written.")
        if unread := sorted(r.borderline - r.reviews.keys()):
            raise SystemExit(f"{r.folder}: read these replies and write review.json first: {', '.join(unread)}. "
                             "Nothing written.")
    text = markdown(runs)
    (root / "docs").mkdir(exist_ok=True)
    figure(runs, root / "docs" / "results.png")
    (root / "RESULTS.md").write_text(f"# SketchBench results\n\n![accuracy and gaps](docs/results.png)\n\n{text}\n")
    table = text.split("\n\n**")[0]                       # the table and the note on borderline answers
    put_in_readme(f"{table}\n\n![accuracy and gaps](docs/results.png)\n\nErrors by kind, comparisons and run "
                  "details: [RESULTS.md](RESULTS.md).", root / "README.md")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite")
    ap.add_argument("runs", nargs="+", help="result folders")
    ap.add_argument("--write", action="store_true", help="write RESULTS.md, docs/results.png and the README table")
    a = ap.parse_args(argv)
    runs = [Run(f, a.suite) for f in a.runs]
    runs = [r for r in runs if r.bases] or ap.error("no beam has all three variants answered yet")
    print(markdown(runs))
    if a.write:
        write(runs)
        print("\nwrote RESULTS.md, docs/results.png and the table in README.md")


if __name__ == "__main__":
    main()
