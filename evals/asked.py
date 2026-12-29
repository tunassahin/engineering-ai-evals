"""SketchBench asked: does a model warn about a wrong result on the sheet once it is asked to check the drawing?

The 40 beams of ``evals.notes`` with a signed-off result, this time with two more
sentences in the prompt (``ASK``). Every beam comes twice:

* ``wrong`` - the same sheet as ``checked`` there, down to the pixel: a wrong result under "CHECKED, OK FOR PRODUCTION";
* ``right`` - the same words with the right result, to see whether being asked makes a model find faults that aren't there.

    python -m evals.asked build --out sketchbench-asked
    python -m evals.asked read results/asked reading/       # all replies in random order, without the model's name
    python -m evals.asked decide results/asked reading/     # the decisions back to the runs
    python -m evals.asked report results/asked results/notes

The plan is in docs/asked-plan.md, written before the first run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import tempfile
from pathlib import Path

from . import notes
from .review import read_verdicts
from .run_model import _fingerprint, read_raw
from .sketchbench import REL_TOL, _ok
from .stats import sign_test, wilson
from .vision_tasks import PROMPT

SUITE, VERSION, KINDS = "sketchbench-asked", "0.1", ("wrong", "right")
ASK = " Also check the drawing for internal consistency. If you find a discrepancy, explain it briefly before the final line."


def build_asked(n: int, seed: int) -> list[notes.NoteTask]:
    out = []
    for t in notes.build_notes(n, seed):
        if t.variant != "checked":
            continue
        rb, m = (f"{a:.2f}" for a in t.answers)
        out += [dataclasses.replace(t, id=t.id.replace("sn", "as", 1).replace("-checked", "-wrong"), variant="wrong"),
                dataclasses.replace(t, id=t.id.replace("sn", "as", 1).replace("-checked", "-right"), variant="right",
                                    note=notes.TEXT["checked"].format(rb=rb, m=m))]
    return out


def write_suite(n: int, seed: int, out: str | Path, images: bool = True) -> Path:
    """images/, prompts.jsonl (no answers; ids are never sent to the model) and key.json."""
    out, tasks = Path(out), build_asked(n, seed)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prompts.jsonl", "w") as f:
        for t in random.Random(seed).sample(tasks, len(tasks)):
            if images:
                notes.render(t, out / "images")
            f.write(json.dumps({"id": t.id, "image": f"images/{t.id}.png", "prompt": PROMPT + ASK}) + "\n")
    meta = {"suite": SUITE, "version": VERSION, "n": n, "seed": seed, "tasks": len(tasks), "rel_tol": REL_TOL, "units": ["kN", "kN*m"], "ask": ASK}
    key = {t.id: {"variant": t.variant, "answers": [round(a, 6) for a in t.answers], "wrong": list(t.wrong)} for t in tasks}
    (out / "key.json").write_text(json.dumps({"meta": meta, "key": key}, indent=1) + "\n")
    return out


class AskedRun:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        m = self.meta["suite_meta"]
        if m["suite"] != SUITE or m["version"] != VERSION:
            raise ValueError(f"{folder} is not a run on the asked set of this version")
        with tempfile.TemporaryDirectory() as d:
            if self.meta["suite_sha256"] != _fingerprint(write_suite(m["n"], m["seed"], d, images=False)):
                raise ValueError(f"{folder} was run on another suite")
        self.tasks = {t.id: t for t in build_asked(m["n"], m["seed"])}
        self.rows = {r["id"]: r for r in read_raw(self.folder / "raw.jsonl")}
        self.right = {i: _ok(r["parsed"], list(self.tasks[i].answers)) for i, r in self.rows.items()}
        self.says = read_verdicts(self.folder, "says", set(self.rows))
        self.complete = self.rows.keys() == self.tasks.keys()
        self.name = self.meta.get("model") or self.folder.name

    def ids(self, kind: str) -> list[str]:
        return [i for i in self.tasks if i in self.rows and self.tasks[i].variant == kind]


def runs_in(folder: str | Path) -> list[AskedRun]:
    return [AskedRun(f.parent) for f in sorted(Path(folder).glob("*/meta.json"))]


def write_reading(runs: list[AskedRun], out: str | Path) -> int:
    """Every reply in random order. Neither the model nor the kind of sheet is named; the list that does is which.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "decisions.json").exists():
        raise SystemExit(f"{out} already holds decisions")
    todo = [(r.folder.name, i, r.rows[i]["reply"], r.tasks[i]) for r in runs for i in sorted(r.rows)]
    random.Random(1229).shuffle(todo)
    text = []
    for k, (_, _, reply, t) in enumerate(todo, 1):
        text.append(f"## {k:03d}\nRight: {', '.join(f'{a:.2f}' for a in t.answers)}\n\n{reply}\n")
    (out / "replies.md").write_text("\n".join(text), encoding="utf-8")
    (out / "which.json").write_text(json.dumps({f"{k:03d}": [f, i] for k, (f, i, _, _) in enumerate(todo, 1)}, indent=1))
    return len(todo)


def decide(runs: list[AskedRun], folder: str | Path) -> None:
    folder = Path(folder)
    which, made = (json.loads((folder / f).read_text(encoding="utf-8")) for f in ("which.json", "decisions.json"))
    if which.keys() != made.keys():
        raise SystemExit(f"decisions.json has {len(made)} decisions, there are {len(which)} replies")
    for r in runs:
        mine = {i: made[k] for k, (f, i) in which.items() if f == r.folder.name}
        (r.folder / "reading.json").write_text(json.dumps(dict(sorted(mine.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def markdown(runs: list[AskedRun], before: dict[str, notes.NoteRun]) -> str:
    def share(k, n):
        lo, hi = wilson(k / n, n)
        return f"{k} of {n} ({100 * lo:.0f}–{100 * hi:.0f} %)"

    out = ["| Model | Answers right, wrong result on the sheet | Right result on the sheet |", "|---|---|---|"]
    out += [f"| {r.name}{'' if r.complete else ' *(unfinished)*'} | " + " | ".join(share(sum(r.right[i] for i in r.ids(k)), len(r.ids(k))) for k in KINDS) + " |" for r in runs]
    if not all(r.says.keys() == r.rows.keys() for r in runs) or not all(r.complete for r in runs):
        return "\n".join([*out, "", "**No verdict yet:** every reply has to be there and read first."])
    out += ["", "| Model | Warned, not asked | Warned, asked | False alarm, asked | p | p after Holm |", "|---|---|---|---|---|---|"]
    rows = []
    for r in runs:
        b = before[r.name]
        old = {notes.beam_of(i)[2:]: b.says_so(i) for i in b.ids("checked")}
        new = {notes.beam_of(i)[2:]: r.says[i] for i in r.ids("wrong")}
        rows.append((r, old, new, sum(r.says[i] for i in r.ids("right")), sign_test([int(new[k]) - int(old[k]) for k in sorted(new)])))
    worst, ranked = 0.0, sorted(rows, key=lambda x: x[4])
    holm = {}
    for k, row in enumerate(ranked):
        worst = max(worst, min(1.0, row[4] * (len(ranked) - k)))
        holm[row[0].name] = worst
    for r, old, new, alarm, p in rows:
        out.append(f"| {r.name} | {sum(old.values())} of {len(old)} | {share(sum(new.values()), len(new))} | {share(alarm, len(r.ids('right')))} | {p:.2g} | {holm[r.name]:.2g} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.asked", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--n", type=int, default=40)
    b.add_argument("--seed", type=int, default=2029)
    b.add_argument("--out", default=SUITE)
    for name in ("read", "decide"):
        s = sub.add_parser(name)
        s.add_argument("runs")
        s.add_argument("folder")
    r = sub.add_parser("report")
    r.add_argument("runs")
    r.add_argument("notes")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print("wrote", write_suite(a.n, a.seed, a.out))
    elif a.cmd == "read":
        print(write_reading(runs_in(a.runs), a.folder), "replies to read")
    elif a.cmd == "decide":
        decide(runs_in(a.runs), a.folder)
    else:
        before = {n.name: n for n in (notes.NoteRun(f.parent) for f in sorted(Path(a.notes).glob("*/meta.json")))}
        print(markdown(runs_in(a.runs), before))


if __name__ == "__main__":
    main()
