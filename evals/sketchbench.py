"""SketchBench: a scalable, regenerable version of the beam tasks.

Every base task comes in three variants that share the same text prompt:

* ``original``   - the sketch as generated;
* ``perturbed``  - one load changed in value and position, so both answers
                   move by at least 10 % (see ``vision_tasks._perturb``);
* ``distractor`` - the original sketch plus a note with facts that cannot
                   change the answer (section, material, Young's modulus).
                   The beam is statically determinate, so its reactions and
                   bending moments do not depend on stiffness or material.

Two numbers come out of a run besides plain accuracy:

* perturbation gap = acc(original) - acc(perturbed): does the model read the
  figure, or answer what a typical beam "should" give?
* distractor drop  = acc(original) - acc(distractor): does irrelevant data
  in the figure pull the model off course?

Sets are deterministic in (n, seed). A public dev set uses a published seed;
a held-out set uses a seed that is never published, so its images and answers
exist only where they are generated.

    python -m evals.sketchbench build --n 100 --seed 2027 --out sketchbench-dev
    python -m evals.sketchbench grade sketchbench-dev/key.json answers.json
    python -m evals.report sketchbench-dev results/*/        # intervals, errors, figure
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
from pathlib import Path

from .vision_tasks import PROMPT, BeamTask, _base_task, _perturb, render

VARIANTS = ("original", "perturbed", "distractor")
REL_TOL = 0.02          # same as the 6-task set: displayed values are rounded
SUITE_VERSION = "0.2"   # 0.2: no beam appears twice in a suite

# Facts that change nothing for a statically determinate beam with point loads.
_SECTIONS = ["IPE 160", "IPE 200", "IPE 240", "HEA 160", "HEB 200", "RHS 150x100x6"]
_MATERIALS = [("S235", 210), ("S275", 210), ("S355", 210), ("EN AW-6061", 69),
              ("C45", 205)]


def _distractor_note(rng: random.Random) -> str:
    section = rng.choice(_SECTIONS)
    grade, e_gpa = rng.choice(_MATERIALS)
    return f"Section: {section}\nMaterial: {grade}\nE = {e_gpa} GPa"


def build_suite(n: int, seed: int) -> list[BeamTask]:
    """n base tasks x 3 variants, grouped by base task. Deterministic in (n, seed).

    No beam appears twice, neither as an original nor as somebody's perturbed twin:
    a repeated figure would count one observation as two.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    rng, rng_p, rng_d = (random.Random(x) for x in (seed, seed * 7919 + 1, seed * 7919 + 2))
    seen = set()

    def fresh(draw):
        for _ in range(1000):
            t = draw()
            if (t.span, t.loads) not in seen:
                seen.add((t.span, t.loads))
                return t
        raise ValueError(f"n = {n} is more than the generator can fill without repeating a beam")

    out = []
    for k in range(1, n + 1):
        orig = fresh(lambda: _base_task(rng, f"sb{seed}-{k:04d}"))
        pert = dataclasses.replace(fresh(lambda: _perturb(orig, rng_p)), id=f"{orig.id}-p")
        dist = dataclasses.replace(orig, id=f"{orig.id}-d", variant="distractor",
                                   note=_distractor_note(rng_d))
        out += [orig, pert, dist]
    return out


def answer_key(tasks: list[BeamTask]) -> dict:
    return {t.id: {"variant": t.variant, "answers": [round(a, 6) for a in t.answers],
                   "n_loads": len(t.loads), "span": t.span} for t in tasks}


def write_suite(n: int, seed: int, out: str | Path, render_images: bool = True) -> Path:
    """Write images/, prompts.jsonl (no answers, no variant labels) and key.json."""
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    tasks = build_suite(n, seed)
    order = random.Random(seed).sample(tasks, len(tasks))   # variants not adjacent
    with open(out / "prompts.jsonl", "w") as f:
        for t in order:
            if render_images:
                render(t, out / "images", headroom=True)
            f.write(json.dumps({"id": t.id, "image": f"images/{t.id}.png",
                                "prompt": PROMPT}) + "\n")
    meta = {"suite": "sketchbench", "version": SUITE_VERSION, "n": n, "seed": seed,
            "tasks": len(tasks), "rel_tol": REL_TOL, "units": ["kN", "kN*m"]}
    (out / "key.json").write_text(json.dumps({"meta": meta, "key": answer_key(tasks)},
                                             indent=1) + "\n")
    return out


# --- grading -------------------------------------------------------------------

def within(got: float, expected: float, rel_tol: float) -> bool:
    """At most rel_tol away, measured from the expected value. math.isclose measures from the larger of the two,
    which lets a bit more in above than below."""
    return abs(got - expected) <= rel_tol * abs(expected) + 1e-9


def _ok(got, expected: list[float], rel_tol: float = REL_TOL) -> bool:
    if not isinstance(got, (list, tuple)) or len(got) != len(expected):
        return False
    try:
        return all(within(float(g), e, rel_tol)
                   for g, e in zip(got, expected))
    except (TypeError, ValueError):
        return False


def grade_suite(key: dict, answers: dict) -> dict:
    """Accuracy per variant, gap metrics, and accuracy by number of loads.

    Missing or malformed answers count as wrong, so skipping items never helps.
    """
    entries = key["key"]
    right: dict[str, list[bool]] = {v: [] for v in VARIANTS}
    by_loads: dict[int, list[bool]] = {}
    for tid, e in entries.items():
        ok = _ok(answers.get(tid), e["answers"])
        right[e["variant"]].append(ok)
        if e["variant"] == "original":
            by_loads.setdefault(e["n_loads"], []).append(ok)

    def acc(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    s = {f"acc_{v}": acc(right[v]) for v in VARIANTS}
    s["perturbation_gap"] = s["acc_original"] - s["acc_perturbed"]
    s["distractor_drop"] = s["acc_original"] - s["acc_distractor"]
    s["overall"] = acc([x for v in VARIANTS for x in right[v]])
    s["answered"] = sum(1 for tid in entries if tid in answers)
    s["tasks"] = len(entries)
    s["by_n_loads"] = {str(k): acc(v) for k, v in sorted(by_loads.items())}
    return s


def _pct(x: float) -> str:
    return "—" if x != x else f"{100 * x:.1f} %"


def _pp(x: float) -> str:
    return "—" if x != x else f"{100 * x:+.1f} pp"


def report(key: dict, runs: dict[str, dict]) -> str:
    """Markdown table: one row per run, best overall first."""
    rows = sorted(((name, grade_suite(key, ans)) for name, ans in runs.items()),
                  key=lambda r: -r[1]["overall"])
    m = key["meta"]
    lines = [f"SketchBench v{m['version']}, seed {m['seed']}, {m['n']} base tasks "
             f"({m['tasks']} images), tolerance ±{100 * m['rel_tol']:g} %", "",
             "| Run | Original | Perturbed | Distractor | Perturbation gap | "
             "Distractor drop | Answered |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in rows:
        lines.append(f"| {name} | {_pct(s['acc_original'])} | {_pct(s['acc_perturbed'])} | "
                     f"{_pct(s['acc_distractor'])} | {_pp(s['perturbation_gap'])} | "
                     f"{_pp(s['distractor_drop'])} | {s['answered']}/{s['tasks']} |")
    return "\n".join(lines)


def _load(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.sketchbench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="generate a suite")
    b.add_argument("--n", type=int, default=100, help="base tasks (images = 3n)")
    b.add_argument("--seed", type=int, default=2027)
    b.add_argument("--out", default="sketchbench-dev")
    g = sub.add_parser("grade", help="score one answers file")
    g.add_argument("key")
    g.add_argument("answers")
    r = sub.add_parser("report", help="markdown table for several runs")
    r.add_argument("key")
    r.add_argument("answers", nargs="+", help="answers.json files; the run name is "
                                              "the parent folder")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        out = write_suite(a.n, a.seed, a.out)
        print(f"wrote {3 * a.n} tasks to {out}/ (prompts.jsonl, images/, key.json)")
    elif a.cmd == "grade":
        print(json.dumps(grade_suite(_load(a.key), _load(a.answers)), indent=2))
    else:
        runs = {Path(p).parent.name: _load(p) for p in a.answers}
        print(report(_load(a.key), runs))


if __name__ == "__main__":
    main()
