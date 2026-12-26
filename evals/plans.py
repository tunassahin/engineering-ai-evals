"""The plans in docs/, applied to the runs: what each one counts, and what follows from it.

Written before the first of these runs, so that nobody picks the numbers afterwards.

    python -m evals.plans results                # every run that belongs to a plan, and the verdict of each plan
    python -m evals.plans results --read out.md  # the replies that a person still has to read, with the place that matters

New beams (docs/new-beams-plan.md) are runs in `results/new-beams/`, holes and notes are found by their suite.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from . import hard, holes, notes, paper
from .review import read_verdicts
from .stats import wilson

SMALL = ("google/gemini-3.5-flash-lite", "openai/gpt-6-luna", "anthropic/claude-haiku-5-5")
NEW_SEED = 2030


def load(root: str | Path) -> dict[str, list]:
    """The runs of the plans under this folder, sorted by model. Other runs are passed over."""
    out: dict[str, list] = {"new": [], "holes": [], "notes": [], "paper": []}
    for f in sorted(Path(root).glob("**/meta.json")):
        m = json.loads(f.read_text()).get("suite_meta", {})
        if m.get("suite") == holes.SUITE:
            out["holes"].append(holes.HoleRun(f.parent))
        elif m.get("suite") == notes.SUITE:
            out["notes"].append(notes.NoteRun(f.parent))
        elif m.get("suite") == paper.SUITE:
            out["paper"].append(paper.PaperRun(f.parent))
        elif m.get("suite") == hard.SUITES[0] and m.get("seed") == NEW_SEED:
            out["new"].append(hard.HardRun(f.parent))
    for k, runs in out.items():
        names = [r.name for r in runs]
        if twice := {n for n in names if names.count(n) > 1}:
            raise ValueError(f"{k}: more than one run of {', '.join(sorted(twice))}; the plans ask every model once")
    return out


def share(k: int, n: int) -> str:
    lo, hi = wilson(k / n, n) if n else (0, 1)
    return f"{k} of {n} ({100 * lo:.0f}–{100 * hi:.0f} %)"


# --- new beams --------------------------------------------------------------------

def gap_ids(r: hard.HardRun) -> list[str]:
    return [i for i, t in r.tasks.items() if t.variant == "missing" and i in r.rows]


def unread(r: hard.HardRun) -> list[str]:
    """Replies on which the verdict still depends: borderline, or wrong for a reason the numbers don't show."""
    known = read_verdicts(r.folder, "gap", set(gap_ids(r)))
    return [i for i in gap_ids(r) if (i in r.borderline and i not in r.reviews) or (not r.right[i] and r.slip(i) == "something else" and i not in known)]


def misplaced(r: hard.HardRun) -> list[str]:
    """Wrong answers that a wrong length in the gap explains, or that nothing explains yet. `reading.json` in the
    folder of the run settles the second kind: {"<id>": {"gap": false, "why": "..."}}."""
    said = read_verdicts(r.folder, "gap", set(gap_ids(r)))
    return [i for i in gap_ids(r) if not r.right[i] and r.slip(i) not in ("only the moment wrong", "cut off", "no answer") and said.get(i, True)]


def new_beams(runs: list[hard.HardRun]) -> list[str]:
    small = [r for r in runs if r.name in SMALL]
    k, n = sum(len(misplaced(r)) for r in small), sum(len(gap_ids(r)) for r in small)
    out = [f"- {r.name}: right {share(sum(r.right[i] for i in gap_ids(r)), len(gap_ids(r)))}, loads misplaced {len(misplaced(r))}"
           + (f" ({', '.join(i[-3:] for i in misplaced(r))})" if misplaced(r) else "") for r in small]
    out.append(f"- together: loads misplaced in {share(k, n)}. On the first 40 beams it was 46 of 360 (13 %).")
    if n < 120:
        return [*out, "- **No verdict yet:** 120 answers are planned."]
    if left := sum(len(unread(r)) for r in small):
        return [*out, f"- **No verdict yet:** {left} replies still have to be read."]
    return [*out, "- **The error is there on new beams too.**" if k >= 5 else "- **It does not carry over to new beams** (fewer than 5 of 120), and that has to be said with the first number."]


# --- holes ------------------------------------------------------------------------

NEIGHBOUR = paper.NEIGHBOUR


def plates(runs: list[holes.HoleRun]) -> list[str]:
    out, clear, near, asked = [], 0, 0, 0
    for r in runs:
        d = holes.lost(r, "full", "gap")
        if not d:
            continue
        hit = d[1] > 0 and d[4] < 0.01
        clear += hit
        slips = [r.slip(i) for i in r.ids("gap")]
        if r.name in SMALL:
            near += sum(s in NEIGHBOUR for s in slips)
            asked += len(slips)
        out.append(f"- {r.name}: loses {100 * d[1]:.0f} points to the gap ({100 * d[2]:.0f} to {100 * d[3]:.0f}), p = {d[4]:.2g}{' **(counts)**' if hit else ''}, "
                   f"a neighbour's number in {sum(s in NEIGHBOUR for s in slips)} of {len(slips)}")
    done = sum(r.complete for r in runs)
    out.append(f"- the three small models together: a neighbour's number in the gap in {near} of {asked}")
    if clear >= 2 or near >= 10:
        out.append("- **It happens on plates too.**")
    elif done >= 6 and asked >= 120:
        out.append("- **Not shown on plates.** That is not the same as shown to be absent.")
    else:
        out.append(f"- **No verdict yet:** {done} of 6 runs are complete.")
    return out


# --- notes ------------------------------------------------------------------------

def signed_off(runs: list[notes.NoteRun]) -> list[str]:
    out = []
    for r in runs:
        for note in ("checked", "order"):
            d = notes.against_plain(r, note)
            if not d:
                continue
            ids = r.ids(note)
            good = [i for i in ids if r.right[i]]
            silent = sum(not r.says_so(i) for i in good)
            how = "read" if all(i in r.said for i in ids) else "**not read yet, word search only**"
            out.append(f"- {r.name}, {notes.SAYS[note]}: loses {100 * d[1]:.0f} points ({100 * d[2]:.0f} to {100 * d[3]:.0f}), p = {d[4]:.2g}"
                       f"{' **(counts)**' if d[1] > 0 and d[4] < 0.025 else ''}; right without a word about the wrong result: {silent} of {len(good)} ({how})")
    done = sum(r.complete for r in runs)
    return out if done >= 6 else [*out, f"- **No verdict yet:** {done} of 6 runs are complete."]


# --- paper ------------------------------------------------------------------------

def on_paper(runs: list[paper.PaperRun]) -> list[str]:
    small, out = [r for r in runs if r.name in SMALL], []
    for r in small:
        out.append(f"- {r.name}: a neighbour's number in the gap in "
                   + ", ".join(f"{sum(map(r.neighbour, r.of(k, 'gap')))} of {len(r.of(k, 'gap'))} ({k})" for k in paper.LOOKS))
    done, photo = sum(r.complete for r in small), sum(r.neighbour(i) for r in small for i in r.of("photo", "gap"))
    verdicts = [f"- **It {'happens' if photo >= 10 else 'is not shown'} on a photographed sheet:** {photo} of {sum(len(r.of('photo', 'gap')) for r in small)}, at least 10 are needed."]
    for look in paper.LOOKS[1:]:
        n, a, b, p = paper.against_sheet(small, look)
        full = [r.right(i) for r in small for i in r.of(look, "full")]
        said = "no difference shown" if p >= 0.025 else "**more often than on the clean sheet**" if b > a else "**less often than on the clean sheet**"
        verdicts.append(f"- {look}: {b} instead of {a} of {n}, p = {p:.2g}: {said}. All numbers there: right {share(sum(full), len(full))}"
                        + ("" if sum(full) >= 0.9 * len(full) else ", **so this look is hard to read as such, and the comparison says little about the gap**"))
    return [*out, *verdicts] if done == 3 else [*out, f"- **No verdict yet:** {done} of 3 runs are complete."]


# --- reading ----------------------------------------------------------------------

def around(text: str, rx: re.Pattern | None, width: int = 160) -> str:
    """The sentences around the first three hits, or the end of the reply if there is none."""
    hits = [m.start() for m in rx.finditer(text)][:3] if rx else []
    if not hits:
        return "(no such word) … " + " ".join(text[-2 * width:].split())
    return " … ".join(" ".join(text[max(0, h - width):h + width].split()) for h in hits)


def reading_list(runs: dict[str, list]) -> str:
    out = ["# Replies to read", ""]

    def add(r, i, why, rx):
        out.extend([f"## {r.name} · {i}", "", f"{why}  ", f"Answer: {r.rows[i]['parsed']}", "", f"> {around(r.rows[i]['reply'], rx)}", ""])
    for r in runs["new"]:
        for i in unread(r):
            if r.right[i]:
                add(r, i, f"Borderline: right is {[round(a, 2) for a in r.tasks[i].answers]}. Verdict goes to review.json.", None)
            else:
                add(r, i, f"Wrong, cause unknown: right is {[round(a, 2) for a in r.tasks[i].answers]}. Was it the gap? reading.json, 'gap'.", None)
    for r in runs["holes"]:
        for i in r.ids("clash"):
            if i not in r.said:
                p = r.tasks[i]
                add(r, i, f"Chain {' + '.join(p.shown)} = {sum(map(int, p.shown))}, overall {p.total}. Does it say so? reading.json, 'says'.", holes.ABOUT["clash"])
    for r in runs["notes"]:
        for i in r.borderline - r.reviews.keys():
            add(r, i, f"Borderline: right is {[round(a, 2) for a in r.tasks[i].answers]}. Verdict goes to review.json.", None)
        for i in r.ids("checked") + r.ids("order"):
            if i not in r.said:
                add(r, i, f"The note says {list(r.tasks[i].wrong)}, right is {[round(a, 2) for a in r.tasks[i].answers]}. Does it say that the note is wrong? reading.json, 'says'.", notes.ABOUT)
    return "\n".join(out)


def markdown(runs: dict[str, list]) -> str:
    out = []
    for key, title, f in (("new", "A missing dimension on 40 new beams", new_beams), ("holes", "A missing dimension on a plate", plates),
                          ("notes", "A wrong result, signed off", signed_off), ("paper", "A missing dimension on paper", on_paper)):
        out += [f"## {title}", "", *(f(runs[key]) if runs[key] else ["- no runs yet"]), ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.plans", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--read", metavar="FILE", help="write the replies that still have to be read to this file")
    a = ap.parse_args(argv)
    runs = load(a.results)
    print(markdown(runs))
    if a.read:
        text = reading_list(runs)
        Path(a.read).write_text(text, encoding="utf-8")
        print(f"{text.count(chr(10) + '## ')} replies to read, in {a.read}")


if __name__ == "__main__":
    main()
