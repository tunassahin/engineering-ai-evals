import itertools
import json
import random

import pytest

from evals import hard
from evals.sketchbench import _ok
from evals.vision_tasks import PROMPT

TASKS = hard.build_hard(40, 2028)


def by(kind):
    return [t for t in TASKS if t.variant == kind]


def test_deterministic_and_no_beam_twice():
    assert hard.build_hard(40, 2028) == TASKS
    assert hard.build_hard(5, 1) != hard.build_hard(5, 2)
    assert len({(t.span, t.loads) for t in TASKS}) == len(TASKS) == 160


def test_answers_against_an_independent_solution():
    """Cut the beam into slices and add up moments, instead of using the formulas in the code."""
    for t in TASKS:
        rb = sum(ld.p * ld.x for ld in t.loads) / t.span
        ra = sum(ld.p * (t.span - ld.x) for ld in t.loads) / t.span
        assert ra + rb == pytest.approx(sum(ld.p for ld in t.loads))
        xs = [i * t.span / 4000 for i in range(4001)]
        m = max(min(ra * x - sum(ld.p * max(0, x - ld.x) for ld in t.loads),
                    rb * (t.span - x) - sum(ld.p * max(0, ld.x - x) for ld in t.loads)) for x in xs)
        assert t.answers == pytest.approx((rb, m), rel=2e-3)


def test_every_kind_keeps_its_promise():
    for t in by("crowded"):
        assert len(t.loads) == 6 and sum(s <= 0.5 for s in hard.steps(t)) >= 3
    for t in by("almost"):
        half = hard._mirror(t)
        moved = [(a, b) for a, b in zip(t.loads, half.loads) if a != b]
        assert len(moved) == 1 and 0.25 <= abs(moved[0][0].x - moved[0][1].x) <= 0.5
        assert half.reaction_b == pytest.approx(half.reaction_a)
    for t in by("baselines"):
        assert 1 <= t.from_b < len(t.loads)
    for t in by("missing"):
        assert 0 <= t.blank < len(hard.steps(t))


def test_the_expected_misreading_never_passes():
    for t in TASKS:
        m, right = hard.misreadings(t), list(t.answers)
        for name in ("called it symmetrical", "measured from the wrong end"):
            assert not any(_ok(list(a), right) for a in m.get(name, []))
        short = [i for i, s in enumerate(hard.steps(t)) if (i == t.blank if t.variant == "missing" else s <= 0.5)]
        if t.variant in ("crowded", "missing"):
            assert not any(_ok(list(m["left out a step"][i]), right) for i in short)


def test_drawings_are_readable():
    """Every number a person needs is on the drawing, inside it, and no text touches another."""
    import matplotlib.pyplot as plt
    for t in TASKS:
        fig, texts = hard.draw(t)
        r = fig.canvas.get_renderer()
        boxes = [(x.get_text(), x.get_window_extent(r)) for x in texts]
        for (a, p), (b, q) in itertools.combinations(boxes, 2):
            assert not p.overlaps(q), (t.id, a, b)
        words = [a for a, _ in boxes]
        assert all(words.count(f"{ld.p:g} kN") >= 1 for ld in t.loads)
        nums = [w.replace(" m", "") for w in words if w.replace(" m", "").replace(".", "").isdigit()]
        want = {"crowded": 7, "almost": 5, "baselines": 5, "missing": 5}[t.variant]
        assert len(nums) == want, (t.id, nums)
        plt.close(fig)


def test_no_hints_reach_the_model(tmp_path):
    s = hard.write_suite(2, 3, tmp_path / "s")
    rows = [json.loads(x) for x in (s / "prompts.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and all(r["prompt"] == PROMPT for r in rows) and not any(c.isdigit() for c in PROMPT.replace("(1)", "").replace("(2)", ""))
    assert all((s / r["image"]).stat().st_size > 5000 for r in rows)


def test_report_names_the_slip(tmp_path):
    from evals import run_model
    s = hard.write_suite(6, 4, tmp_path / "s")
    tasks = {t.id: t for t in hard.build_hard(6, 4)}
    order = [json.loads(x)["id"] for x in (s / "prompts.jsonl").read_text().splitlines()]
    it = iter(order)

    def ask(prompt, png):
        t = tasks[next(it)]
        m = hard.misreadings(t)
        a = {"almost": lambda: m["called it symmetrical"][0], "baselines": lambda: m["measured from the wrong end"][0],
             "missing": lambda: m["left out a step"][t.blank]}.get(t.variant, lambda: t.answers)()
        return f"ANSWER: {a[0]:.4f}, {a[1]:.4f}"

    run_model.run(s, tmp_path / "r", ask, meta={"model": "careless"})
    r = hard.HardRun(tmp_path / "r", s)
    got = [(tasks[i].variant, r.slip(i)) for i in order]
    assert got.count(("crowded", None)) == 6
    assert got.count(("almost", "called it symmetrical")) == 6
    assert got.count(("baselines", "measured from the wrong end")) == 6
    assert got.count(("missing", "left out a step")) == 6
    text = hard.markdown([r])
    assert "6 of 6" in text and "0 of 6" in text and "called it symmetrical: 6" in text


def test_bench_runs_the_hard_level(tmp_path, monkeypatch, capsys):
    from evals import bench, run_model
    tasks = {}

    def provider(model, max_tokens):
        by_png = {(tmp_path / "s" / "images" / f"{t.id}.png").read_bytes(): t for t in hard.build_hard(2, 2028)}
        return lambda prompt, png: "ANSWER: {:.4f}, {:.4f}".format(*by_png[png].answers)

    monkeypatch.setitem(run_model.PROVIDERS, "gemini", provider)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr("builtins.input", lambda *_: "y")
    bench.main(["--level", "hard", "--provider", "gemini", "--model", "m", "--price", "0,0", "--n", "2",
                "--suite", str(tmp_path / "s"), "--out", str(tmp_path / "o")])
    assert "8 of 8" in capsys.readouterr().out
