"""SketchBench hard: four kinds of beam drawings, each built around one way to misread a figure.

The first model on the public set solved 296 of 300 beams, so that set can no
longer tell good models apart. Three of its four mistakes were about reading: a
0.5 m step left out or counted twice next to a support, and two loads called
"symmetrical" that were not. Every kind here isolates one demand on reading:

* ``crowded``   - six loads and at least three steps of 0.25 or 0.5 m in one chain;
* ``almost``    - a mirror image with one load moved by 0.25 or 0.5 m;
* ``baselines`` - some loads dimensioned from A, the others from B, as on a real drawing;
* ``missing``   - one step of the chain has no number; it follows from the overall span.

The physics is the same as in the public set (point loads on a simply supported
beam), and so are the prompt, the tolerance and the answer format. A lower score
is therefore about the drawing. For every kind the answer that the expected
misreading would give is far outside the tolerance, and `slip` recognises it.

    python -m evals.bench --level hard --provider gemini --model <model> --price 0,0 --rpm 8
    python -m evals.hard report sketchbench-hard results/<model>-hard

With ``--text`` the same 160 beams are given in words, with the same numbers and
nothing drawn. A mistake that is still there in words is not about seeing.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .review import CLOSE, borderline, read_reviews
from .run_model import _fingerprint, read_raw
from .sketchbench import REL_TOL, _ok
from .stats import wilson
from .vision_tasks import PROMPT, BeamTask, Load

KINDS = ("crowded", "almost", "baselines", "missing")
VERSION = "0.1"
SAYS = {
    "crowded": "six loads, many short steps",
    "almost": "almost symmetrical",
    "baselines": "dimensions from both ends",
    "missing": "one dimension to work out",
}
_P = (4, 5, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20)
SUITES = ("sketchbench-hard", "sketchbench-hard-text", "sketchbench-hard-marked")     # drawn, in words, drawn with a "?"
FAR = 2.5 * REL_TOL             # a trap answer is at least this far from the right one


@dataclass(frozen=True)
class HardTask(BeamTask):
    from_b: int = 0             # baselines: the last so many loads are dimensioned from B
    blank: int = -1             # missing: this step of the chain carries no number


def _passes(a, b) -> bool:
    """The grader's rule from before 27 December 2026. Only for choosing beams: with another rule the published seeds would give other beams."""
    return all(math.isclose(x, y, rel_tol=REL_TOL, abs_tol=1e-9) for x, y in zip(a, b))


def _far(a, b) -> bool:
    """Would the grader tell these two answers apart with room to spare, in the reaction and overall?"""
    return abs(a[0] - b[0]) > FAR * abs(b[0])


def steps(t: BeamTask) -> list[float]:
    st = [0.0, *(ld.x for ld in t.loads), t.span]
    return [b - a for a, b in zip(st, st[1:])]


def _from_steps(t: BeamTask, st: list[float]) -> tuple[float, float]:
    """The answers for the same loads on another chain of dimensions."""
    x, loads = 0.0, []
    for ld, s in zip(t.loads, st):
        x += s
        loads.append(Load(ld.p, x))
    return BeamTask("", x + st[-1], tuple(loads), "").answers


def misreadings(t: HardTask) -> dict[str, list[tuple[float, float]]]:
    """What the known ways to misread this drawing would give."""
    st, W = steps(t), sum(ld.p for ld in t.loads)
    out = {"left out a step": [_from_steps(t, st[:i] + [0.0] + st[i + 1:]) for i in range(len(st))],
           "counted a step twice": [_from_steps(t, st[:i] + [2 * s] + st[i + 1:]) for i, s in enumerate(st)]}
    if t.variant == "almost":
        out["called it symmetrical"] = [(W / 2, m) for m in (_mirror(t).max_moment, _moment_with(t, W / 2))]
        rb = t.answers[0]           # worked out from the figure, and then R_A = R_B, so that they no longer add up to W
        out["right reaction at B, then A = B"] = [(rb, _moment_left(t, rb, x)) for x in (*(ld.x for ld in t.loads), t.span / 2)]
    if t.variant == "baselines":
        k = len(t.loads) - t.from_b
        moved = tuple(sorted((*t.loads[:k], *(Load(ld.p, t.span - ld.x) for ld in t.loads[k:])), key=lambda ld: ld.x))
        out["measured from the wrong end"] = [BeamTask("", t.span, moved, "").answers]
    if t.variant == "missing" and t.blank < len(t.loads):
        x, slid = 0.0, []           # the numbers that are there, used one after the other as if there were no gap
        for ld, s in zip(t.loads, st[:t.blank] + st[t.blank + 1:]):
            x += s
            slid.append(Load(ld.p, x))
        out["put the next number into the gap"] = [BeamTask("", t.span, tuple(slid), "").answers]
    return out


def _moment_left(t: BeamTask, ra: float, x: float) -> float:
    """The moment at x for this reaction at A, worked out from the left."""
    return ra * x - sum(o.p * (x - o.x) for o in t.loads if o.x < x)


def _moment_with(t: BeamTask, rb: float) -> float:
    """Largest moment under a load if someone takes R_B = rb and works in from the left."""
    ra = sum(ld.p for ld in t.loads) - rb
    return max(_moment_left(t, ra, ld.x) for ld in t.loads)


def _mirror(t: BeamTask) -> BeamTask:
    """The symmetrical beam that an `almost` task was made from: the first half, reflected."""
    half = [ld for ld in t.loads[:len(t.loads) // 2]]
    return BeamTask("", t.span, tuple(half + [Load(ld.p, t.span - ld.x) for ld in reversed(half)]), "")


def _grid(rng: random.Random, span: float, n: int, step: float = 0.25) -> list[float]:
    return sorted(rng.sample([i * step for i in range(1, round(span / step))], n))


def _draw_one(kind: str, rng: random.Random, name: str) -> HardTask | None:
    """One candidate, or None if it doesn't meet the contract of its kind."""
    if kind == "crowded":
        span = rng.choice([5.0, 6.0, 7.0])
        t = HardTask(name, span, tuple(Load(float(rng.choice(_P)), x) for x in _grid(rng, span, 6)), kind)
        if sum(s <= 0.5 for s in steps(t)) < 3:
            return None
        # leaving out any short step, or counting it twice, has to show in the answer
        near = [i for i, s in enumerate(steps(t)) if s <= 0.5]
        bad = [m for v in misreadings(t).values() for i, m in enumerate(v) if i in near]
        return t if sum(not _passes(m, t.answers) for m in bad) == len(bad) else None
    if kind == "almost":
        span = rng.choice([5.0, 6.0, 7.0, 8.0])
        xs = _grid(rng, span / 2, 2, 0.5)
        ps = [float(rng.choice(_P)) for _ in xs]
        left = [Load(p, x) for p, x in zip(ps, xs)]
        right = [Load(ld.p, span - ld.x) for ld in reversed(left)]
        i = rng.randrange(2)
        x = right[i].x + rng.choice([-0.5, -0.25, 0.25, 0.5])
        right[i] = Load(right[i].p, x)
        if not (span / 2 < right[0].x < right[1].x < span):
            return None
        t = HardTask(name, span, tuple(left + right), kind)
        return t if _far((sum(ld.p for ld in t.loads) / 2, 0), t.answers) else None
    n = 4
    span = rng.choice([6.0, 7.0, 8.0, 9.0])
    t = HardTask(name, span, tuple(Load(float(rng.choice(_P)), x) for x in _grid(rng, span, n)), kind,
                 from_b=rng.choice([1, 2, 3]) if kind == "baselines" else 0,
                 blank=rng.randrange(n + 1) if kind == "missing" else -1)
    if min(steps(t)) < 0.5:
        return None
    if kind == "baselines":
        return t if all(_far(m, t.answers) for m in misreadings(t)["measured from the wrong end"]) else None
    without = _from_steps(t, [0.0 if i == t.blank else s for i, s in enumerate(steps(t))])
    return t if _far(without, t.answers) else None


def build_hard(n: int, seed: int) -> list[HardTask]:
    """n tasks of every kind. Deterministic in (n, seed); no beam appears twice."""
    if n < 1:
        raise ValueError("n must be at least 1")
    out, seen = [], set()
    for k, kind in enumerate(KINDS):
        rng = random.Random(seed * 7919 + k)
        for i in range(1, n + 1):
            for _ in range(5000):
                t = _draw_one(kind, rng, f"sh{seed}-{kind}-{i:03d}")
                if t and (t.span, t.loads) not in seen:
                    seen.add((t.span, t.loads))
                    out.append(t)
                    break
            else:
                raise ValueError(f"n = {n} is more than the generator can fill")
    return out


# --- the same task in words ------------------------------------------------------

TEXT_PROMPT = PROMPT.replace("The figure shows a simply supported beam with a pin at A and a roller at B.",
                             "A simply supported beam has a pin at A and a roller at B.") \
                    .replace("the loads and dimensions shown in the figure", "the loads and dimensions given below")


def describe(t: HardTask) -> str:
    """Exactly what the drawing says, no more: the same numbers, and the same one missing."""
    n, st = len(t.loads), steps(t)
    out = ["Point loads, all vertical and downward, in order from A to B: "
           + ", ".join(f"load {i} is {ld.p:g} kN" for i, ld in enumerate(t.loads, 1)) + "."]
    if t.variant == "baselines":
        k = n - t.from_b
        dims = [f"A to load {i}: {ld.x:g} m" for i, ld in enumerate(t.loads[:k], 1)]
        dims += [f"load {i} to B: {t.span - ld.x:g} m" for i, ld in enumerate(t.loads[k:], k + 1)]
    else:
        ends = ["A", *(f"load {i}" for i in range(1, n + 1)), "B"]
        dims = [f"{a} to {b}: " + ("not given" if i == t.blank else f"{s:g} m")
                for i, (a, b, s) in enumerate(zip(ends, ends[1:], st))]
    if t.variant in ("baselines", "missing"):
        dims.append(f"A to B: {t.span:g} m")
    return "\n".join([*out, "Dimensions along the beam:", *(f"- {d}" for d in dims)])


# --- drawing ---------------------------------------------------------------------

def draw(t: HardTask, marked: bool = False):
    """The figure and its text objects. Lengths are to scale; no text touches another (tested).
    With `marked`, a dimension without a number carries a question mark."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon

    L, W = t.span, 12.0                       # W: drawing width in inches between the supports
    u = W / L                                 # inches per metre
    fig, ax = plt.subplots(figsize=(W + 1.6, 5.4))
    ax.set_xlim(-0.8, W + 0.8)
    ax.set_ylim(-3.0, 2.4)
    ax.set_aspect("equal")
    ax.axis("off")
    texts = []

    def say(x, y, s, **kw):
        texts.append(ax.text(x, y, s, **({"ha": "center", "va": "center"} | kw)))

    ax.plot([0, W], [0, 0], color="black", lw=7, solid_capstyle="butt")
    ax.add_patch(Polygon([[0, -0.05], [-0.17, -0.36], [0.17, -0.36]], closed=True, fc="white", ec="black", lw=1.5))
    ax.add_patch(Circle((W, -0.2), 0.15, fc="white", ec="black", lw=1.5))
    ax.plot([W - 0.28, W + 0.28], [-0.36, -0.36], color="black", lw=1.5)
    say(-0.42, -0.2, "A", fontsize=15, weight="bold")
    say(W + 0.45, -0.2, "B", fontsize=15, weight="bold")

    level, last = 0, [-9.0, -9.0, -9.0]       # labels of close neighbours go to different heights
    for ld in t.loads:
        x = ld.x * u
        level = next(k for k in (0, 1, 2) if x - last[k] > 0.85)
        last[level] = x
        top = 0.95 + 0.42 * level
        ax.annotate("", xy=(x, 0.06), xytext=(x, top), arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#c0392b", shrinkA=0, shrinkB=0))
        say(x, top + 0.17, f"{ld.p:g} kN", fontsize=12.5, color="#c0392b")

    def dim(a, b, y, s):
        ax.annotate("", xy=(a, y), xytext=(b, y), arrowprops=dict(arrowstyle="<->", lw=1, color="#34495e", shrinkA=0, shrinkB=0))
        for e in (a, b):
            ax.plot([e, e], [y - 0.1, -0.45], color="#95a5a6", lw=0.7, zorder=0)
        if s:
            say((a + b) / 2, y - 0.2, s, fontsize=12 if b - a > 0.75 else 9.5, color="#1f2d3a",
                bbox=dict(fc="white", ec="none", pad=0.6))

    if t.variant == "baselines":
        k = len(t.loads) - t.from_b
        rows = [(0, ld.x * u, ld.x) for ld in t.loads[:k]]
        back = [(ld.x * u, W, L - ld.x) for ld in reversed(t.loads[k:])]
        y = -0.8
        for i in range(max(len(rows), len(back))):
            both = [r[i] for r in (rows, back) if i < len(r)]
            clash = len(both) == 2 and both[0][1] > both[1][0]
            for a, b, m in both:
                dim(a, b, y, f"{m:g} m")
                if clash:
                    y -= 0.5
            y -= 0 if clash else 0.5
        dim(0, W, y, f"{L:g} m")
        ax.set_ylim(y - 0.5, 2.4)
    else:
        st = [0.0, *(ld.x for ld in t.loads), L]
        for i, (a, b) in enumerate(zip(st, st[1:])):
            narrow = (b - a) * u < 0.75
            dim(a * u, b * u, -0.85, "?" * marked if i == t.blank else f"{b - a:g}" + ("" if narrow else " m"))
        if t.variant == "missing":
            dim(0, W, -1.55, f"{L:g} m")
            ax.set_ylim(-2.1, 2.4)
        else:
            ax.set_ylim(-1.5, 2.4)
            say(W + 0.45, -1.05, "[m]", fontsize=11, color="#34495e")
    return fig, texts


def render(t: HardTask, out_dir: str | Path, marked: bool = False) -> Path:
    import matplotlib.pyplot as plt
    fig, _ = draw(t, marked)
    out = Path(out_dir) / f"{t.id}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return out


def suite_tasks(m: dict) -> list[HardTask]:
    """The tasks of a suite, from its meta: all four kinds, or only `missing` for the drawings with a question mark."""
    return [t for t in build_hard(m["n"], m["seed"]) if m["suite"] != SUITES[2] or t.variant == "missing"]


def write_suite(n: int, seed: int, out: str | Path, text: bool = False, images: bool = True, marked: bool = False) -> Path:
    """images/, prompts.jsonl (no answers; ids are never sent to the model) and key.json. With text, no images.
    `marked`: only the beams with a missing dimension, drawn the same but with a question mark in the gap."""
    if text and marked:
        raise ValueError("in words the missing dimension is always marked")
    out, suite = Path(out), SUITES[2 if marked else text]
    tasks = suite_tasks({"suite": suite, "n": n, "seed": seed})
    order = random.Random(seed).sample(tasks, len(tasks))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prompts.jsonl", "w") as f:
        for t in order:
            if text:
                f.write(json.dumps({"id": t.id, "prompt": f"{TEXT_PROMPT}\n\n{describe(t)}"}) + "\n")
                continue
            if images:
                render(t, out / "images", marked)
            f.write(json.dumps({"id": t.id, "image": f"images/{t.id}.png", "prompt": PROMPT}) + "\n")
    meta = {"suite": suite, "version": VERSION, "n": n, "seed": seed, "tasks": len(tasks),
            "rel_tol": REL_TOL, "units": ["kN", "kN*m"]}
    key = {t.id: {"variant": t.variant, "answers": [round(a, 6) for a in t.answers]} for t in tasks}
    (out / "key.json").write_text(json.dumps({"meta": meta, "key": key}, indent=1) + "\n")
    return out


# --- report ----------------------------------------------------------------------

class HardRun:
    """A run on the hard set, scored. The suite is only needed to check that it is the one the run was made with;
    without a folder for it, the same suite is built again from its size and seed."""

    def __init__(self, folder: str | Path, suite: str | Path | None = None):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        if suite is None:
            m = self.meta["suite_meta"]
            if m["suite"] not in SUITES:
                raise ValueError(f"{folder} is not a run on the hard set")
            with tempfile.TemporaryDirectory() as d:
                self._score(write_suite(m["n"], m["seed"], d, m["suite"] == SUITES[1], images=False, marked=m["suite"] == SUITES[2]), folder)
        else:
            self._score(suite, folder)

    def _score(self, suite: str | Path, folder: str | Path) -> None:
        if self.meta["suite_sha256"] != _fingerprint(Path(suite)):
            raise ValueError(f"{folder} was run on another suite")
        m = json.loads((Path(suite) / "key.json").read_text())["meta"]
        if m["suite"] not in SUITES or m["version"] != VERSION:
            raise ValueError("not a SketchBench hard suite of this version")
        self.tasks = {t.id: t for t in suite_tasks(m)}
        self.rows = {r["id"]: r for r in read_raw(self.folder / "raw.jsonl")}
        self.right = {i: _ok(r["parsed"], list(self.tasks[i].answers)) for i, r in self.rows.items()}
        self.borderline = {i for i, ok in self.right.items() if ok and borderline(self.rows[i]["parsed"], self.tasks[i].answers)}
        self.reviews = read_reviews(self.folder, self.borderline)
        self.right |= {i: v["right"] for i, v in self.reviews.items()}
        self.complete = self.rows.keys() == self.tasks.keys()
        self.name = self.meta.get("model") or self.folder.name
        self.text, self.marked = m["suite"] == SUITES[1], m["suite"] == SUITES[2]

    def slip(self, i: str) -> str | None:
        """Which known misreading gives this wrong answer to within rounding, if any. Only a guess: the reply says what happened."""
        if self.right[i]:
            return None
        r, t = self.rows[i], self.tasks[i]
        if r.get("truncated"):
            return "cut off"
        if r["parsed"] is None:
            return "no answer"
        for name, answers in reversed(list(misreadings(t).items())):      # the kind's own trap first
            if any(_ok(r["parsed"], list(a), CLOSE) for a in answers):
                return name
        if name := next((n for n, k in (("only the moment wrong", 0), ("only the reaction wrong", 1))
                         if _ok([r["parsed"][k]], [t.answers[k]], CLOSE)), None):
            return name
        return "something else"


def markdown(runs: list[HardRun]) -> str:
    m = runs[0].meta["suite_meta"]
    how = dict(zip(SUITES, ("drawings of each kind", "beams of each kind, given in words",
                            "drawings with a question mark where a dimension is missing")))[m["suite"]]
    out = [f"SketchBench hard v{m['version']}, seed {m['seed']}: {m['n']} "
           f"{how}, both numbers within "
           f"±{100 * m['rel_tol']:g} %. 95 % intervals in brackets.", "",
           "| Model | " + " | ".join(SAYS[k].capitalize() for k in KINDS) + " | All |", "|---|" + "---|" * (len(KINDS) + 1)]

    def cell(xs):
        if not xs:
            return "—"
        lo, hi = wilson(sum(xs) / len(xs), len(xs))
        return f"{sum(xs)} of {len(xs)} ({100 * lo:.0f}–{100 * hi:.0f} %)"

    for r in runs:
        by = {k: [ok for i, ok in r.right.items() if r.tasks[i].variant == k] for k in KINDS}
        out.append(f"| {r.name}{'' if r.complete else ' *(unfinished)*'} | " + " | ".join(cell(by[k]) for k in KINDS)
                   + f" | {cell(list(r.right.values()))} |")
    for r in runs:
        if unread := sorted(r.borderline - r.reviews.keys()):
            out += ["", f"**{r.name}: inside the tolerance but more than {100 * CLOSE:g} % off, still to be read by hand:** "
                    + ", ".join(unread)]
    for r in runs:
        slips = [s for i in r.rows if (s := r.slip(i))]
        if slips:
            out += ["", f"**What {r.name} got wrong**, going by the numbers it gave", ""]
            out += [f"- {s}: {slips.count(s)}" for s in sorted(set(slips), key=lambda s: -slips.count(s))]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.hard", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="generate a suite")
    b.add_argument("--n", type=int, default=40, help="drawings of each kind")
    b.add_argument("--seed", type=int, default=2028)
    b.add_argument("--text", action="store_true", help="the same beams in words, without a drawing")
    b.add_argument("--marked", action="store_true", help="only the beams with a missing dimension, with a question mark in the gap")
    b.add_argument("--out")
    r = sub.add_parser("report", help="score finished runs")
    r.add_argument("suite")
    r.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print("wrote", write_suite(a.n, a.seed, a.out or SUITES[2 if a.marked else a.text], a.text, marked=a.marked))
    else:
        print(markdown([HardRun(f, a.suite) for f in a.runs]))


if __name__ == "__main__":
    main()
