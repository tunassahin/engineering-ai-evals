"""Borderline answers: found by the grader, decided by a person, and nothing else can be touched."""

import json
from pathlib import Path

import pytest

from evals import report, sketchbench, text_tasks
from evals.review import CLOSE, borderline, read_reviews

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "results" / "gemini-3.5-flash-lite"


def test_three_digits_are_never_borderline():
    for k in range(1000, 10000, 7):                       # 1.000 ... 9.999
        x = k / 1000
        assert not borderline([float(f"{x:.3g}")], [x])
    assert borderline([11.5, 22.75], [11.5, 23.0]) and not borderline([11.5, 23.05], [11.5, 23.0])


def test_the_published_run(tmp_path):
    suite = sketchbench.write_suite(100, 2027, tmp_path, render_images=False)
    r = report.Run(RUN, suite)
    assert r.complete and r.borderline == {"sb2027-0059-d"} == set(r.reviews)
    assert sum(r.right.values()) == 296
    assert r.error("sb2027-0059-d") == "moment only"
    assert r.errors() == {"moment only": 1, "both": 3}
    # the reply itself: it names 22.75 although it had worked out 23
    text = next(x["reply"] for x in map(json.loads, (RUN / "raw.jsonl").read_text().splitlines())
                if x["id"] == "sb2027-0059-d")
    assert "= 23\\text" in text and "22.75" in text.split("maximum bending moment occurs")[-1]


def test_an_unread_borderline_answer_blocks_publishing(tmp_path):
    suite = sketchbench.write_suite(100, 2027, tmp_path / "s", render_images=False)
    run = tmp_path / "run"
    run.mkdir()
    for f in ("raw.jsonl", "meta.json"):
        (run / f).write_text((RUN / f).read_text())
    r = report.Run(run, suite)
    assert sum(r.right.values()) == 297 and "Not read yet: 1" in report.markdown([r])
    with pytest.raises(SystemExit, match="read these replies"):
        report.write([r], tmp_path)


@pytest.mark.parametrize("review, message", [
    ({"b": {"right": True, "why": "x"}}, "not a borderline answer"),
    ({"a": {"right": "yes", "why": "x"}}, "needs 'right'"),
    ({"a": {"right": False, "why": " "}}, "needs 'right'"),
])
def test_reviews_are_checked(tmp_path, review, message):
    (tmp_path / "review.json").write_text(json.dumps(review))
    with pytest.raises(ValueError, match=message):
        read_reviews(tmp_path, {"a"})


# --- the tolerances of the text tasks, against the methods they have to tell apart -------

def test_the_shaft_task_refuses_the_other_failure_theory():
    t = text_tasks.by_id("shaft-min-diameter")
    m, tq = 80.0, 7500 / (2 * 3.141592653589793 * 960 / 60)
    tresca = t.answer * ((4 * m**2 + 4 * tq**2) / (4 * m**2 + 3 * tq**2)) ** (1 / 6)
    assert tresca / t.answer - 1 > 2 * t.rel_tol


def test_the_vessel_task_accepts_the_asme_formula():
    t = text_tasks.by_id("vessel-wall-thickness")
    asme = 2.0 * 400 / (250 / 3 - 0.6 * 2.0)
    assert abs(asme / t.answer - 1) < t.rel_tol < 0.5
    assert CLOSE < 0.01
