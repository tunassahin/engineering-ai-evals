"""Is it the drawing? The same beams, once drawn and once in words, for every model that has both runs.

    python -m evals.compare results/*/
    python -m evals.compare results/*/ --kind missing

A beam that a model gets wrong from the drawing and right in words is a reading
problem. One that it gets wrong both ways is not. Differences are paired: only
beams that were answered both ways count.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable
from pathlib import Path

from .hard import KINDS, SAYS, SUITES, HardRun
from .stats import paired_difference, sign_test

TRAPS = {   # the misreadings that a kind was built for
    "crowded": ("left out a step", "counted a step twice"),
    "almost": ("called it symmetrical", "right reaction at B, then A = B"),
    "baselines": ("measured from the wrong end",),
    "missing": ("put the next number into the gap", "left out a step"),
}


def load(folders: Iterable[str | Path]) -> list[HardRun]:
    """Every run on the hard set among these folders; other runs are passed over."""
    out = []
    for f in sorted(map(Path, folders)):
        meta = f / "meta.json"
        if meta.exists() and json.loads(meta.read_text())["suite_meta"]["suite"] in SUITES:
            out.append(HardRun(f))
    return out


def pairs(runs: Iterable[HardRun]) -> list[tuple[HardRun, HardRun]]:
    """(drawn, in words) for every model with both, on the same beams."""
    runs = list(runs)

    def who(r):
        m = r.meta["suite_meta"]
        return r.meta.get("provider"), r.name, m["n"], m["seed"]
    words = {who(r): r for r in runs if r.text}
    return [(r, words[who(r)]) for r in runs if not (r.text or r.marked) and who(r) in words]


def both(drawn: HardRun, words: HardRun, kind: str | None = None) -> list[str]:
    return [i for i, t in drawn.tasks.items() if i in drawn.right and i in words.right and kind in (None, t.variant)]


def says_symmetrical(r: HardRun, i: str) -> bool:
    return bool(re.search("symmetr", r.rows[i]["reply"], re.I))


def markdown(done: list[tuple[HardRun, HardRun]], kind: str = "almost") -> str:
    out = ["Right answers from the drawing → right answers for the same beams in words.", "",
           "| Model | " + " | ".join(SAYS[k].capitalize() for k in KINDS) + " | All | Words minus drawing [points] |",
           "|---|" + "---|" * (len(KINDS) + 2)]
    for d, w in done:
        cells = []
        for k in (*KINDS, None):
            ids = both(d, w, k)
            cells.append(f"{sum(d.right[i] for i in ids)} → {sum(w.right[i] for i in ids)} of {len(ids)}" if ids else "—")
        ids = both(d, w)
        gap = ("{:+.0f} ({:+.0f} to {:+.0f})".format(*(100 * x for x in paired_difference([w.right[i] for i in ids], [d.right[i] for i in ids])))
               if ids else "—")
        note = "" if d.complete and w.complete else " *(unfinished)*"
        out.append(f"| {d.name}{note} | " + " | ".join(cells) + f" | {gap} |")

    sym = kind == "almost"
    out += ["", f"**{SAYS[kind].capitalize()}, beam by beam.** The trap is " + " or ".join(f"“{t}”" for t in TRAPS[kind])
            + ", recognised by the numbers in the answer.", "",
            "| Model | Wrong only from the drawing | Wrong only in words | Wrong both ways | p | In the trap: drawing, words"
            + (" | Reply mentions symmetry: drawing, words |" if sym else " |"),
            "|---|" + "---|" * (6 if sym else 5)]
    for d, w in done:
        ids = both(d, w, kind)
        dw, ww = [not d.right[i] for i in ids], [not w.right[i] for i in ids]
        two = sum(a and b for a, b in zip(dw, ww))
        p = sign_test([a - b for a, b in zip(dw, ww)])
        trap = [sum(r.slip(i) in TRAPS[kind] for i in ids) for r in (d, w)]
        row = [d.name, sum(dw) - two, sum(ww) - two, two, "< 0.001" if p < 0.001 else f"{p:.2g}", f"{trap[0]}, {trap[1]}"]
        if sym:
            row.append(", ".join(str(sum(says_symmetrical(r, i) for i in ids)) for r in (d, w)))
        out.append("| " + " | ".join(map(str, row)) + " |")
    out += ["", "p: exact sign test on the beams that came out differently, two-sided. Not corrected for the number of models."]
    for r in (r for pair in done for r in pair):
        if unread := sorted(r.borderline - r.reviews.keys()):
            out += ["", f"**{r.name}{' in words' if r.text else ''}: still to be read by hand:** " + ", ".join(unread)]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.compare", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="result folders; those that are not on the hard set are passed over")
    ap.add_argument("--kind", choices=KINDS, default="almost")
    a = ap.parse_args(argv)
    runs = load(a.runs)
    done = pairs(runs)
    alone = [r for r in runs if not any(r in p for p in done)]
    if done:
        print(markdown(done, a.kind))
    for r in alone:
        print(f"{'' if not done else chr(10)}{r.name}: only {'in words' if r.text else 'with the question mark' if r.marked else 'from the drawing'}, nothing to compare it with yet.")
    if not runs:
        raise SystemExit("No runs on the hard set in these folders.")


if __name__ == "__main__":
    main()
