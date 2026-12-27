"""SketchBench holes: is a missing dimension also overlooked on a part, where nothing has to be calculated but a sum?

A plate with a row of five holes and one chain of dimensions, plus the overall
length. The question: how far is each hole from the left edge? The answer shows
directly which length the model used for every step of the chain, so nobody has
to guess what happened. Every plate is drawn four times:

* ``full``   - every number is there;
* ``gap``    - one step of the chain has no number; it follows from the overall length;
* ``marked`` - the same with a question mark in the gap;
* ``clash``  - one step carries a wrong number, so the chain doesn't add up to the overall length.

The lines are to scale and the same in all four. The prompt is the same too and
doesn't ask anyone to check the drawing. For ``clash`` there is no right answer:
what counts is whether the reply says that the drawing contradicts itself.

    python -m evals.holes build --out sketchbench-holes
    python -m evals.holes report sketchbench-holes results/<model>-holes
"""

from __future__ import annotations

import argparse
import json
import random
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from .review import read_verdicts
from .run_model import _S, _fingerprint, last_answer, read_raw
from .stats import paired_difference, sign_test, wilson

KINDS = ("full", "gap", "marked", "clash")
SUITE, VERSION, HOLES = "sketchbench-holes", "0.1", 5
SAYS = {"full": "all numbers", "gap": "one missing", "marked": "one missing, marked “?”", "clash": "chain doesn't add up"}
TOL = 0.5                       # mm. Every dimension is a multiple of 5 mm, so nothing has to be rounded
PROMPT = ("The drawing shows a plate with a row of five holes. Using only the dimensions in the drawing, find the distance "
          "of the centre of each hole from the left edge of the plate, in mm, from left to right.")
FORMAT = ("\n\nShow your working briefly, then end with one final line of the form\n"
          "ANSWER: <hole 1>, <hole 2>, <hole 3>, <hole 4>, <hole 5>")
_NUM = r"[-+]?\d+(?:\.\d*)?"
_LINE = re.compile(rf"ANSWER{_S}:{_S}\**{_S}({_NUM})(?:{_S}mm)?" + rf"{_S}[,;]{_S}({_NUM})(?:{_S}mm)?" * (HOLES - 1) + r"[\s.*$`~]*\Z", re.I)


def parse(reply: str) -> list[float] | None:
    """The five numbers on the last ANSWER line, or None if it says anything else or isn't the end of the reply."""
    text = reply.replace("\u2212", "-")
    at = last_answer(text)
    found = None if at is None else _LINE.match(text, at)
    return [float(x) for x in found.groups()] if found else None


@dataclass(frozen=True)
class Plate:
    id: str
    steps: tuple[int, ...]      # left edge, five holes, right edge: the true lengths, in mm
    height: int
    dia: int
    kind: str = "full"
    at: int = 0                 # the step without a number, or with the wrong one
    wrong: int = 0              # the number that `clash` shows there

    @property
    def total(self) -> int:
        return sum(self.steps)

    @property
    def shown(self) -> tuple[str, ...]:
        s = list(map(str, self.steps))
        if self.kind != "full":
            s[self.at] = {"marked": "?", "clash": str(self.wrong)}.get(self.kind, "")
        return tuple(s)

    @property
    def answer(self) -> list[int]:
        return places(self.steps)


def places(steps) -> list[int]:
    return [sum(steps[:i]) for i in range(1, HOLES + 1)]


def _plate(rng: random.Random, name: str) -> Plate | None:
    steps = tuple(rng.randrange(20, 95, 5) for _ in range(HOLES + 1))
    at = rng.randrange(HOLES)                    # never the last step: no hole comes after it
    wrong = steps[at] + rng.choice([-25, -20, -15, -10, 10, 15, 20, 25])
    p = Plate(name, steps, rng.choice([60, 70, 80]), rng.choice([8, 9, 10, 12]), at=at, wrong=wrong)
    near = [steps[j] for j in (at - 1, at + 1) if j >= 0]
    if not 230 <= p.total <= 350 or wrong < 15 or wrong in steps:
        return None
    if min(abs(n - steps[at]) for n in near) < 10 or len(set(near)) < len(near):
        return None                              # a neighbour's number in the gap has to show, and which neighbour's
    return p


def build_holes(n: int, seed: int) -> list[Plate]:
    """n plates x 4 drawings. Deterministic in (n, seed); no plate appears twice."""
    if n < 1:
        raise ValueError("n must be at least 1")
    rng, out, seen = random.Random(seed * 7919 + 23), [], set()
    for i in range(1, n + 1):
        while not (p := _plate(rng, f"ho{seed}-{i:03d}")) or p.steps in seen:
            pass
        seen.add(p.steps)
        out += [replace(p, id=f"{p.id}-{k}", kind=k) for k in KINDS]
    return out


# --- drawing ---------------------------------------------------------------------

def draw(p: Plate):
    """The drawing and its text objects."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    W, u = 12.0, 12.0 / p.total
    h, mid = p.height * u, p.height * u / 2
    fig, ax = plt.subplots(figsize=(14.2, h + 4.0))
    ax.set_xlim(-1.5, W + 0.7)
    ax.set_ylim(-2.6, h + 1.4)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    texts = []

    def say(x, y, s, **kw):
        texts.append(ax.text(x, y, s, **({"ha": "center", "va": "center", "fontsize": 13} | kw)))

    def arrow(a, b):
        ax.annotate("", xy=a, xytext=b, arrowprops=dict(arrowstyle="<|-|>", lw=0.9, color="black", shrinkA=0, shrinkB=0, mutation_scale=11))

    thin = dict(color="black", lw=0.7)
    ax.add_patch(Rectangle((0, 0), W, h, fc="none", ec="black", lw=2))
    r = max(p.dia * u / 2, 0.14)
    xs = [x * u for x in p.answer]
    for x in xs:
        ax.add_patch(Circle((x, mid), r, fc="none", ec="black", lw=2))
        ax.plot([x, x], [mid - r - 0.2, mid + r + 0.2], ls=(0, (9, 3, 2, 3)), **thin)
    ax.plot([-0.25, W + 0.25], [mid, mid], ls=(0, (14, 4, 3, 4)), **thin)
    y, below = -0.85, -1.85
    for x in xs:
        ax.plot([x, x], [mid - r - 0.3, y - 0.12], **thin)
    for x in (0, W):
        ax.plot([x, x], [-0.1, below - 0.12], **thin)
    ends = [0.0, *xs, W]
    for a, b, s in zip(ends, ends[1:], p.shown):
        arrow((a, y), (b, y))
        if s:
            say((a + b) / 2, y + 0.2, s)
    arrow((0, below), (W, below))
    say(W / 2, below + 0.2, str(p.total))
    for e in (0, h):
        ax.plot([-0.1, -1.0], [e, e], **thin)
    arrow((-0.88, 0), (-0.88, h))
    say(-1.1, mid, str(p.height), rotation=90)
    c = xs[-1]
    ax.annotate("", xy=(c + 0.7 * r, mid + 0.7 * r), xytext=(c + 0.55, h + 0.55), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black", shrinkA=0, shrinkB=0))
    say(c + 0.45, h + 0.75, f"{HOLES}× Ø{p.dia}", ha="right")
    say(0, -2.35, "All dimensions in mm. Plate 5 mm thick.", ha="left", fontsize=11)
    return fig, texts


def render(p: Plate, out_dir: str | Path) -> Path:
    import matplotlib.pyplot as plt
    fig, _ = draw(p)
    out = Path(out_dir) / f"{p.id}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out


def write_tasks(tasks: list, meta: dict, out: str | Path, picture=None, ending: str = "png", more=lambda p: {}) -> Path:
    """images/, prompts.jsonl (no answers; ids are never sent to the model) and key.json. `picture` draws one task into a folder."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prompts.jsonl", "w") as f:
        for p in random.Random(meta["seed"]).sample(tasks, len(tasks)):
            if picture:
                picture(p, out / "images")
            f.write(json.dumps({"id": p.id, "image": f"images/{p.id}.{ending}", "prompt": PROMPT}) + "\n")
    key = {p.id: {"kind": p.kind, "answers": p.answer, "shown": list(p.shown), "total": p.total} | more(p) for p in tasks}
    (out / "key.json").write_text(json.dumps({"meta": meta | {"tasks": len(tasks), "tol_mm": TOL}, "key": key}, indent=1) + "\n")
    return out


def write_suite(n: int, seed: int, out: str | Path, images: bool = True) -> Path:
    return write_tasks(build_holes(n, seed), {"suite": SUITE, "version": VERSION, "n": n, "seed": seed}, out, render if images else None)


# --- report ----------------------------------------------------------------------

ABOUT = {
    "gap": re.compile(r"\bmissing\b|unlabel|\b(?:not|isn't|no) (?:\w+ )?(?:given|shown|label\w*|specified|dimensioned|marked|provided|stated)|\bno (?:number|value|dimension)\b"
                      r"|unspecified|unmarked|undimensioned|\bblank\b|\bomitted\b|without a (?:number|value|label|dimension)", re.I),
    "clash": re.compile(r"contradict|inconsisten|discrepan|conflict|mismatch|(?:does|do)(?: not|n't) (?:add|match|agree|equal|sum)|disagree"
                        r"|not (?:add up|equal|match|consistent)", re.I),
}
ABOUT["marked"] = ABOUT["gap"]


class HoleRun:
    """A run, scored. The suite is built again from its size and seed if no folder is given."""

    SUITE, VERSION = SUITE, VERSION
    build, write = staticmethod(build_holes), staticmethod(write_suite)

    def __init__(self, folder: str | Path, suite: str | Path | None = None):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        m = self.meta["suite_meta"]
        if (m["suite"], m["version"]) != (self.SUITE, self.VERSION):
            raise ValueError(f"{folder} is not a run on {self.SUITE} {self.VERSION}")
        if suite is None:
            with tempfile.TemporaryDirectory() as d:
                same = _fingerprint(self.write(m["n"], m["seed"], d, images=False))
        else:
            same = _fingerprint(Path(suite))
        if self.meta["suite_sha256"] != same:
            raise ValueError(f"{folder} was run on another suite")
        self.tasks = {p.id: p for p in self.build(m["n"], m["seed"])}
        self.rows = {r["id"]: r for r in read_raw(self.folder / "raw.jsonl", parse)}
        self.said = read_verdicts(self.folder, "says", {i for i, p in self.tasks.items() if p.kind != "full" and i in self.rows})
        self.complete = self.rows.keys() == self.tasks.keys()
        self.name = self.meta.get("model") or self.folder.name

    def ids(self, kind: str) -> list[str]:
        return [i for i, p in self.tasks.items() if p.kind == kind and i in self.rows]

    def right(self, i: str) -> bool:
        got = self.rows[i]["parsed"]
        return got is not None and all(abs(g - a) <= TOL for g, a in zip(got, self.tasks[i].answer))

    def used(self, i: str) -> float | None:
        """The length that the answer puts at the step without a number, or with the wrong one."""
        got, at = self.rows[i]["parsed"], self.tasks[i].at
        return None if got is None else got[at] - (got[at - 1] if at else 0)

    def slip(self, i: str) -> str | None:
        """What a wrong answer did. The numbers say it; nothing here is a guess about the reply."""
        if self.right(i):
            return None
        p, u = self.tasks[i], self.used(i)
        if u is None:
            return "cut off" if self.rows[i].get("truncated") else "no answer"
        got = self.rows[i]["parsed"]
        if p.kind not in ("full", "clash") and p.at < HOLES - 1:      # the five numbers that are there, used as if there were no gap
            slid = places([s for j, s in enumerate(p.steps) if j != p.at])
            if all(abs(g - a) <= TOL for g, a in zip(got, slid)):
                return "moved the later numbers up"
        rest = [b - a for j, (a, b) in enumerate(zip([0, *got], got)) if j != p.at]
        if any(abs(r - s) > TOL for r, s in zip(rest, (s for j, s in enumerate(p.steps[:HOLES]) if j != p.at))):
            near = [p.steps[j] for j in (p.at - 1, p.at + 1) if j >= 0]
            if p.kind != "clash" and any(abs(u - s) <= TOL for s in near):
                return "a neighbour's number in the gap and another step wrong"
            return "something else"
        if p.kind == "clash":
            return "took the wrong number" if abs(u - p.wrong) <= TOL else "something else"
        for name, j in (("the next number in the gap", p.at + 1), ("the number before in the gap", p.at - 1)):
            if j >= 0 and abs(u - p.steps[j]) <= TOL:
                return name
        return "left the step out" if abs(u) <= TOL else "another number in the gap"

    def says_so(self, i: str) -> bool:
        """Does the reply mention the fault? What a reader wrote into reading.json, or else a search for words."""
        if i in self.said:
            return self.said[i]
        rx = ABOUT.get(self.tasks[i].kind)
        return bool(rx and rx.search(self.rows[i]["reply"]))


def plate_of(task_id: str) -> str:
    return task_id.rsplit("-", 1)[0]


def lost(r: HoleRun, a: str, b: str) -> tuple[int, float, float, float, float] | None:
    """Plates answered both ways, share right in a minus share right in b with its interval, and p."""
    x, y = ({plate_of(i): r.right(i) for i in r.ids(k)} for k in (a, b))
    if not (both := sorted(x.keys() & y.keys())):
        return None
    u, v = [x[k] for k in both], [y[k] for k in both]
    return (len(both), *paired_difference(u, v), sign_test([int(p) - int(q) for p, q in zip(u, v)]))


def cell(ids: list[str], r: HoleRun) -> str:
    if not ids:
        return "—"
    k = sum(map(r.right, ids))
    lo, hi = wilson(k / len(ids), len(ids))
    return f"{k} of {len(ids)} ({100 * lo:.0f}–{100 * hi:.0f} %)"


def markdown(runs: list[HoleRun]) -> str:
    m = runs[0].meta["suite_meta"]
    out = [f"SketchBench holes v{m['version']}, seed {m['seed']}: {m['n']} plates, each drawn four times. Right means all five "
           f"distances. 95 % intervals in brackets.", "",
           "| Model | " + " | ".join(SAYS[k].capitalize() for k in KINDS[:3]) + " | Lost by the gap | p |", "|---|" + "---|" * 5]

    for r in runs:
        d = lost(r, "full", "gap")
        out.append(f"| {r.name}{'' if r.complete else ' *(unfinished)*'} | " + " | ".join(cell(r.ids(k), r) for k in KINDS[:3])
                   + (f" | {100 * d[1]:.0f} points ({100 * d[2]:.0f} to {100 * d[3]:.0f}) | {d[4]:.2g} |" if d else " | — | — |"))
    out += ["", "| Model | What went into the gap when it was wrong | Mentions the missing number | Chain doesn't add up: says so | took the wrong number |", "|---|---|---|---|---|"]
    for r in runs:
        gap, clash = r.ids("gap"), r.ids("clash")
        slips = Counter(filter(None, map(r.slip, gap)))
        out.append(f"| {r.name} | " + ("; ".join(f"{s}: {c}" for s, c in slips.most_common()) or "never wrong")
                   + f" | {sum(map(r.says_so, gap))} of {len(gap)} | {sum(map(r.says_so, clash))} of {len(clash)}"
                   + f" | {sum(r.slip(i) == 'took the wrong number' for i in clash)} of {len(clash)} |")
    if not all(i in r.said for r in runs for i in r.ids("clash")):
        out += ["", "What a reply mentions comes from a search for words where nobody has read it yet."]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.holes", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="draw the set")
    b.add_argument("--n", type=int, default=40, help="plates; every plate is drawn four times")
    b.add_argument("--seed", type=int, default=2031)
    b.add_argument("--out", default=SUITE)
    r = sub.add_parser("report", help="score finished runs")
    r.add_argument("suite")
    r.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print("wrote", write_suite(a.n, a.seed, a.out))
    else:
        print(markdown([HoleRun(f, a.suite) for f in a.runs]))


if __name__ == "__main__":
    main()
