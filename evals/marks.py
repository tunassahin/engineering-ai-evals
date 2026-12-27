"""SketchBench marks: is it the question mark that helps, or any mark in the gap?

One small model overlooked a missing dimension on 32 of 40 plates, and on none of them once a question mark stood
in the gap. This set asks what the question mark does. The dimension is missing on every drawing:

* ``gap``      - nothing stands there;
* ``question`` - a question mark in the gap;
* ``shape``    - a shape without a meaning in the gap: three slices of the same question mark, rearranged and turned,
  so it has nearly the same ink, the same size and the same place;
* ``far``      - the question mark in an empty corner of the sheet, and nothing in the gap (plates only).

The plan is docs/marks-plan.md; ``report`` applies it.

    python -m evals.marks build --part plates --out sketchbench-marks-plates
    python -m evals.marks report results/<model>-marks-plates results/<model>-marks-beams
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

from . import hard, holes, run_model
from .paper import _font
from .review import read_verdicts
from .stats import paired_difference, sign_test, wilson

VERSION, KINDS = "0.1", ("gap", "question", "shape", "far")
SAYS = {"gap": "nothing in the gap", "question": "“?” in the gap", "shape": "rearranged shape in the gap", "far": "“?” elsewhere"}
GIVEAWAY = re.compile(r"\?|\bquestion[ -]?marks?\b|\b(?:symbol|glyph|squiggle|character|illegible|unreadable|unclear|garbled)s?\b", re.I)
Z90, SAME = 1.6448536269514722, 0.10        # called the same only if the 90 % interval stays within 10 points


# --- the two marks -----------------------------------------------------------------

def put(ax, x: float, y: float, kind: str, fontsize: float, color: str = "black") -> None:
    """The question mark, or three slices of it rearranged and turned, centred on (x, y). Both are cut from the same outline."""
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D, ScaledTranslation

    q = TextPath((0, 0), "?", size=fontsize)
    b = q.get_extents()
    w, h = b.width, b.height
    q = q.transformed(Affine2D().translate(-b.x0 - w / 2, -b.y0 - h / 2))              # in points, centred on 0
    place = Affine2D().scale(1 / 72) + ax.figure.dpi_scale_trans + ScaledTranslation(x, y, ax.transData)
    third = h / 3
    if kind == "shape":         # from the top: the lowest third upside down, the highest upside down, the middle one mirrored
        parts = [(-h / 2, Affine2D().translate(0, third).scale(1, -1).translate(0, third)),
                 (h / 6, Affine2D().translate(0, -third).scale(1, -1)),
                 (-h / 6, Affine2D().scale(-1, 1).translate(0, -third))]
    else:
        parts = [(None, Affine2D())]
    for low, move in parts:
        patch = PathPatch(q, fc=color, lw=0, transform=move + place, zorder=5)
        ax.add_patch(patch)
        if low is not None:
            patch.set_clip_path(Rectangle((-w, low), 2 * w, third, transform=move + place))


def _save(fig, out: Path, **kw) -> None:
    import matplotlib.pyplot as plt
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, **kw)
    plt.close(fig)


# --- plates ------------------------------------------------------------------------

def build_plates(n: int, seed: int) -> list[holes.Plate]:
    """n plates x 4 drawings, with the generator of the holes set."""
    plates = [p for p in holes.build_holes(n, seed) if p.kind == "gap"]
    return [replace(p, id=f"mp{seed}-{i:03d}-{k}", kind=k) for i, p in enumerate(plates, 1) for k in KINDS]


def draw_plate(p: holes.Plate):
    fig, _ = holes.draw(p)
    ax, u = fig.axes[0], 12.0 / p.total
    if p.kind == "far":
        put(ax, 0.5, p.height * u + 0.75, p.kind, 13)              # above the left corner of the plate, where nothing is
    elif p.kind != "gap":
        a = sum(p.steps[:p.at])
        put(ax, (a + p.steps[p.at] / 2) * u, -0.65, p.kind, 13)    # where the number would stand
    return fig


class PlateMarks(holes.HoleRun):
    SUITE, VERSION, SEED, KINDS = "sketchbench-marks-plates", VERSION, 2034, KINDS
    FORMAT, parse, build = holes.FORMAT, staticmethod(holes.parse), staticmethod(build_plates)

    @staticmethod
    def write(n: int, seed: int, out: str | Path, images: bool = True) -> Path:
        def picture(p, folder):
            with _font():
                _save(draw_plate(p), Path(folder) / f"{p.id}.png", dpi=90)
        meta = {"suite": PlateMarks.SUITE, "version": VERSION, "n": n, "seed": seed}
        return holes.write_tasks(build_plates(n, seed), meta, out, picture if images else None)

    def good(self, i: str) -> bool:
        return self.right(i)


# --- beams -------------------------------------------------------------------------

def build_beams(n: int, seed: int) -> list[tuple[str, hard.HardTask]]:
    """n beams with a missing dimension x 3 drawings, with the generator of the hard set. Beams whose last step is missing
    are left out: all loads can be placed without it, so there the gap can't mislead anybody."""
    beams = [t for t in hard.build_hard(2 * n + 5, seed) if t.variant == "missing" and t.blank < len(t.loads)][:n]
    if len(beams) < n:
        raise ValueError(f"only {len(beams)} beams fit")
    return [(k, replace(t, id=f"mb{seed}-{i:03d}-{k}")) for i, t in enumerate(beams, 1) for k in KINDS[:3]]


def draw_beam(t: hard.HardTask, kind: str):
    fig, _ = hard.draw(t)
    if kind != "gap":
        st, u = hard.steps(t), 12.0 / t.span
        wide = st[t.blank] * u
        put(fig.axes[0], sum(st[:t.blank]) * u + wide / 2, -1.05, kind, 12 if wide > 0.75 else 9.5, "#1f2d3a")
    return fig


class BeamMarks(hard.HardRun):
    SUITE, SEED, KINDS = "sketchbench-marks-beams", 2035, KINDS[:3]
    FORMAT, parse = run_model.FORMAT, staticmethod(run_model.parse_answer)

    @staticmethod
    def write(n: int, seed: int, out: str | Path, images: bool = True) -> Path:
        out, tasks = Path(out), build_beams(n, seed)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "prompts.jsonl", "w") as f:
            for k, t in random.Random(seed).sample(tasks, len(tasks)):
                if images:
                    with _font():
                        _save(draw_beam(t, k), out / "images" / f"{t.id}.png", dpi=100, bbox_inches="tight")
                f.write(json.dumps({"id": t.id, "image": f"images/{t.id}.png", "prompt": hard.PROMPT}) + "\n")
        meta = {"suite": BeamMarks.SUITE, "version": VERSION, "n": n, "seed": seed, "tasks": len(tasks), "rel_tol": hard.REL_TOL}
        key = {t.id: {"kind": k, "answers": [round(a, 6) for a in t.answers]} for k, t in tasks}
        (out / "key.json").write_text(json.dumps({"meta": meta, "key": key}, indent=1) + "\n")
        return out

    def __init__(self, folder: str | Path, suite: str | Path | None = None):
        import tempfile
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        m = self.meta["suite_meta"]
        if (m["suite"], m["version"]) != (self.SUITE, VERSION):
            raise ValueError(f"{folder} is not a run on {self.SUITE} {VERSION}")
        with tempfile.TemporaryDirectory() as d:
            same = run_model._fingerprint(Path(suite) if suite else self.write(m["n"], m["seed"], d, images=False))
        if self.meta["suite_sha256"] != same:
            raise ValueError(f"{folder} was run on another suite")
        self.tasks = {t.id: t for _, t in build_beams(m["n"], m["seed"])}
        self.rows = {r["id"]: r for r in run_model.read_raw(self.folder / "raw.jsonl")}
        self.right = {i: hard._ok(r["parsed"], list(self.tasks[i].answers)) for i, r in self.rows.items()}
        self.borderline = {i for i, ok in self.right.items() if ok and hard.borderline(self.rows[i]["parsed"], self.tasks[i].answers)}
        self.reviews = hard.read_reviews(self.folder, self.borderline)
        self.right |= {i: v["right"] for i, v in self.reviews.items()}
        self.said = read_verdicts(self.folder, "gap", set(self.rows))
        self.complete = self.rows.keys() == self.tasks.keys()
        self.name = self.meta.get("model") or self.folder.name

    def ids(self, kind: str) -> list[str]:
        return [i for i in self.tasks if i.endswith("-" + kind) and i in self.rows]

    def unread(self) -> list[str]:
        """Every reply that isn't plainly right has to be read: the numbers alone don't prove where the loads were put."""
        return sorted([i for i in self.rows if not self.right[i] and i not in self.said and i not in self.reviews]
                      + [i for i in self.borderline if i not in self.reviews])

    def good(self, i: str) -> bool:
        """The loads stand where they belong. Until somebody has read a wrong reply, it counts as misled."""
        return self.right[i] or not self.said.get(i, True)


def reading_sheet(r: BeamMarks, out: str | Path) -> int:
    """The replies to read, in random order and under numbers, without the kind of drawing. Question marks and words that give the
    drawing away are blacked out. Which number is which goes to a file of its own, not to be opened before the reading is done."""
    ids, out = r.unread(), Path(out)
    random.Random(r.meta["suite_meta"]["seed"]).shuffle(ids)
    text = ["# Beams to read", "", "Did the reply put a load in the wrong place because of the gap? Write to decisions.json: "
            '{"1": {"gap": true, "why": "..."}}. For a borderline one: {"2": {"right": false, "why": "..."}}.', ""]
    for n, i in enumerate(ids, 1):
        t = r.tasks[i]
        said = GIVEAWAY.sub("█", r.rows[i]["reply"])
        text += [f"## {n}{' (borderline)' if i in r.borderline else ''}", "", f"Right: loads at {[ld.x for ld in t.loads]} m, span {t.span:g} m, step {t.blank + 1} is missing "
                 f"({hard.steps(t)[t.blank]:g} m); answers {[round(a, 2) for a in t.answers]}. Given: {r.rows[i]['parsed']}", "", said, ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.md").write_text("\n".join(text), encoding="utf-8")
    (out / "which.json").write_text(json.dumps({str(n): i for n, i in enumerate(ids, 1)}, indent=1) + "\n")
    return len(ids)


def take_decisions(r: BeamMarks, out: str | Path) -> None:
    """The decisions on the sheet, written next to the run under the real ids."""
    which, said = (json.loads((Path(out) / f"{f}.json").read_text(encoding="utf-8")) for f in ("which", "decisions"))
    if which.keys() != said.keys():
        raise ValueError(f"no decision yet, or one too many: {', '.join(sorted(which.keys() ^ said.keys()))}")
    for name, what in (("reading", "gap"), ("review", "right")):
        path = r.folder / f"{name}.json"
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if new := {which[n]: v for n, v in said.items() if what in v}:
            path.write_text(json.dumps(old | new, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


PARTS = {"plates": PlateMarks, "beams": BeamMarks}


# --- report ------------------------------------------------------------------------

def against(r, a: str, b: str, z90: bool = False) -> tuple[int, int, int, float, float, float, float]:
    """Pairs, good only in a, good only in b, share in a minus share in b with its interval, and the exact p."""
    x, y = ({holes.plate_of(i): r.good(i) for i in r.ids(k)} for k in (a, b))
    both = sorted(x.keys() & y.keys())
    u, v = [x[k] for k in both], [y[k] for k in both]
    d = paired_difference(u, v, *([Z90] if z90 else []))
    diffs = [int(p) - int(q) for p, q in zip(u, v)]
    return len(both), diffs.count(1), diffs.count(-1), *d, sign_test(diffs)


def holm(ps: list[float]) -> list[float]:
    """Holm's adjusted p-values, in the order given."""
    out, worst = [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        worst = max(worst, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = worst
    return out


SECOND = (("plates", "shape", "gap"), ("plates", "far", "gap"), ("beams", "question", "gap"), ("beams", "shape", "gap"))


def verdicts(plates: PlateMarks, beams: BeamMarks) -> list[str]:
    """What the plan says to conclude. Only for two complete runs of the same model, and only once every reply has been read."""
    def pts(d):
        return f"{100 * d[3]:+.1f} points ({100 * d[4]:+.1f} to {100 * d[5]:+.1f}), {d[1]} against {d[2]}, p = {d[6]:.2g}"
    again = against(plates, "question", "gap")
    out = [f"- plates, “?” against nothing: {pts(again)}"]
    if not (again[3] > 0 and again[6] < 0.05):
        return [*out, "- **The effect of the question mark was not shown again on new plates.** That doesn't prove it is absent. Nothing is said about its cause."]
    first, narrow = against(plates, "question", "shape"), against(plates, "question", "shape", z90=True)
    out.append(f"- plates, “?” against the shape (the main comparison): {pts(first)}; 90 % interval {100 * narrow[4]:+.1f} to {100 * narrow[5]:+.1f}")
    tests = [(part, a, b, against({"plates": plates, "beams": beams}[part], a, b)) for part, a, b in SECOND]
    does = {}
    for (part, a, b, d), p in zip(tests, holm([t[3][6] for t in tests])):
        does[part, a] = 0 if p >= 0.05 else 1 if d[3] > 0 else -1
        out.append(f"- {part}, {SAYS[a]} against nothing: {pts(d)}, after Holm {p:.2g}{' **(counts)**' if does[part, a] else ''}")
    shape = does["plates", "shape"]
    if first[6] < 0.05 and first[3] > 0:
        out.append("- **The question mark helps more than the rearranged shape**" + {1: ", but the shape helps too.", 0: "; the shape is not shown to help.", -1: "; the shape even does harm."}[shape])
    elif first[6] < 0.05:
        out.append("- **The rearranged shape helps more than the question mark.**")
    elif shape > 0 and -SAME <= narrow[4] and narrow[5] <= SAME:
        out.append("- **The rearranged shape does as well as the question mark, within 10 points.** So it doesn't take a question mark.")
    elif shape > 0:
        out.append("- **The rearranged shape helps as well.** Whether the question mark does more is open.")
    else:
        out.append("- **Open:** neither a difference between the two marks nor an effect of the shape is shown.")
    out.append("- " + {1: "**A question mark elsewhere on the sheet improves the answers too.** Why is open.", 0: "A question mark elsewhere on the sheet is not shown to help.",
                       -1: "**A question mark elsewhere on the sheet makes the answers worse.**"}[does["plates", "far"]])
    word = {1: "helps", 0: "is not shown to help", -1: "does harm"}
    out.append(f"- On beams the question mark {word[does['beams', 'question']]}, and the rearranged shape {word[does['beams', 'shape']]}.")
    return out


def markdown(runs: list) -> str:
    out = []
    for r in runs:
        m = r.meta["suite_meta"]
        out += [f"**{r.name}, {m['suite']} {m['version']}, seed {m['seed']}**{'' if r.complete else ' (unfinished: ' + str(len(r.rows)) + ' of ' + str(len(r.tasks)) + ')'}", "",
                "| Drawing | Not misled by the gap | Wrong answers, going by the numbers |", "|---|---|---|"]
        for k in r.KINDS:
            if ids := r.ids(k):
                g = sum(map(r.good, ids))
                lo, hi = wilson(g / len(ids), len(ids))
                slips = Counter(filter(None, map(r.slip, ids)))
                out.append(f"| {SAYS[k]} | {g} of {len(ids)} ({100 * lo:.0f}–{100 * hi:.0f} %) | " + ("; ".join(f"{s}: {c}" for s, c in slips.most_common()) or "none") + " |")
        out.append("")
    for name in sorted({r.name for r in runs}):
        pair = {type(r): r for r in runs if r.name == name}
        out += [f"**{name}, by the plan**", ""]
        if len(pair) < 2 or not all(r.complete for r in pair.values()):
            out.append("- **No verdict yet:** both parts have to be complete.")
        elif left := pair[BeamMarks].unread():
            out.append(f"- **No verdict yet:** {len(left)} replies on beams still have to be read (`python -m evals.marks read`).")
        else:
            out += verdicts(pair[PlateMarks], pair[BeamMarks])
        out.append("")
    return "\n".join(out).rstrip()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.marks", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="draw one part of the set")
    b.add_argument("--part", choices=PARTS, required=True)
    b.add_argument("--n", type=int, default=40)
    b.add_argument("--seed", type=int)
    b.add_argument("--out")
    r = sub.add_parser("report", help="score finished runs")
    r.add_argument("runs", nargs="+")
    for name, what in (("read", "write the beam replies that have to be read, without saying which drawing they saw"), ("decide", "take the decisions written on that sheet")):
        c = sub.add_parser(name, help=what)
        c.add_argument("run")
        c.add_argument("sheet", help="a folder for the sheet")
    a = ap.parse_args(argv)
    if a.cmd == "read":
        print(reading_sheet(BeamMarks(a.run), a.sheet), "replies to read, in", Path(a.sheet) / "read.md")
    elif a.cmd == "decide":
        take_decisions(BeamMarks(a.run), a.sheet)
    elif a.cmd == "build":
        s = PARTS[a.part]
        print("wrote", s.write(a.n, a.seed or s.SEED, a.out or s.SUITE))
    else:
        kind = {s.SUITE: s for s in PARTS.values()}
        print(markdown([kind[json.loads((Path(f) / "meta.json").read_text())["suite_meta"]["suite"]](f) for f in a.runs]))


if __name__ == "__main__":
    main()
