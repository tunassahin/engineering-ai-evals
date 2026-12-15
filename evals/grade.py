"""Grade model answers against computed ground truth.

    python -m evals.grade --export prompts.jsonl   # prompts only, no answers
    python -m evals.grade answers.json             # score a model's answers

answers.json maps task id -> number (text tasks) or [R_B, M_max] (beam tasks).
The report includes accuracy on original vs. perturbed images: a large gap
means the model is not actually reading the figure.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass

from . import text_tasks, vision_tasks

VISION_REL_TOL = 0.02


@dataclass
class Grade:
    id: str
    kind: str      # "text", "original" or "perturbed"
    correct: bool
    expected: list
    got: object


def _close(got, expected: float, rel_tol: float) -> bool:
    try:
        return math.isclose(float(got), expected, rel_tol=rel_tol, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def grade(answers: dict) -> list[Grade]:
    out = []
    for t in text_tasks.TASKS:
        got = answers.get(t.id)
        out.append(Grade(t.id, "text", _close(got, t.answer, t.rel_tol),
                         [round(t.answer, 4)], got))
    for t in vision_tasks.build():
        got = answers.get(t.id)
        ok = (isinstance(got, (list, tuple)) and len(got) == 2
              and all(_close(g, e, VISION_REL_TOL) for g, e in zip(got, t.answers)))
        out.append(Grade(t.id, t.variant, ok, [round(a, 4) for a in t.answers], got))
    return out


def summary(grades: list[Grade]) -> dict:
    def acc(kind: str) -> float:
        g = [x for x in grades if x.kind == kind]
        return sum(x.correct for x in g) / len(g) if g else float("nan")

    s = {"text": acc("text"), "vision_original": acc("original"),
         "vision_perturbed": acc("perturbed")}
    s["perturbation_gap"] = s["vision_original"] - s["vision_perturbed"]
    s["overall"] = sum(x.correct for x in grades) / len(grades)
    return s


def export_prompts(path: str) -> int:
    rows = [{"id": t.id, "prompt": t.prompt, "unit": t.unit} for t in text_tasks.TASKS]
    rows += [{"id": t.id, "prompt": vision_tasks.PROMPT, "image": t.image}
             for t in vision_tasks.build()]
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("answers", nargs="?", help="JSON file of model answers")
    ap.add_argument("--export", metavar="JSONL", help="write prompts (no answers)")
    a = ap.parse_args()
    if a.export:
        print(f"wrote {export_prompts(a.export)} prompts to {a.export}")
        return
    if not a.answers:
        ap.error("give an answers file or --export")
    with open(a.answers) as f:
        grades = grade(json.load(f))
    for g in grades:
        print(f"{'PASS' if g.correct else 'FAIL'}  {g.kind:<9} {g.id:<24} "
              f"expected {g.expected}  got {g.got}")
    print(json.dumps(summary(grades), indent=2))


if __name__ == "__main__":
    main()
