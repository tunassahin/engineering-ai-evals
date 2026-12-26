import itertools
import json
import random
from collections import Counter
from pathlib import Path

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
        for name in ("called it symmetrical", "measured from the wrong end", "put the next number into the gap"):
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


def test_the_question_mark(tmp_path):
    """The marked drawings are the 40 with a missing dimension, and the question mark is the only difference."""
    import matplotlib.pyplot as plt
    suite = hard.write_suite(3, 5, tmp_path / "m", images=False, marked=True)
    ids = {json.loads(x)["id"] for x in (suite / "prompts.jsonl").read_text().splitlines()}
    tasks = [t for t in hard.build_hard(3, 5) if t.variant == "missing"]
    assert ids == {t.id for t in tasks} == set(json.loads((suite / "key.json").read_text())["key"])
    for t in tasks:
        said = []
        for marked in (False, True):
            fig, texts = hard.draw(t, marked)
            fig.canvas.draw()
            boxes = [x.get_window_extent() for x in texts]
            assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[:i])
            said.append([(x.get_text(), x.get_position()) for x in texts])
            plt.close(fig)
        extra = [x for x in said[1] if x not in said[0]]
        st = [0.0, *(ld.x for ld in t.loads), t.span]
        assert [x for x in said[1] if x in said[0]] == said[0] and [x[0] for x in extra] == ["?"]
        assert extra[0][1][0] == pytest.approx((st[t.blank] + st[t.blank + 1]) / 2 * 12 / t.span)      # in the gap
    with pytest.raises(ValueError):
        hard.write_suite(3, 5, tmp_path / "x", text=True, marked=True)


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


RUN = Path(__file__).resolve().parent.parent / "results" / "gemini-3.5-flash-lite-hard"


def test_the_published_run(tmp_path, monkeypatch):
    monkeypatch.setattr(hard, "_fingerprint", lambda _: json.loads((RUN / "meta.json").read_text())["suite_sha256"])   # no need to draw 160 figures
    monkeypatch.setattr(hard, "render", lambda *_: None)
    s = hard.write_suite(40, 2028, tmp_path)
    r = hard.HardRun(RUN, s)
    assert r.complete and r.borderline == {"sh2028-crowded-021", "sh2028-crowded-037"} == set(r.reviews)
    got = {k: sum(ok for i, ok in r.right.items() if r.tasks[i].variant == k) for k in hard.KINDS}
    assert got == {"crowded": 32, "almost": 21, "baselines": 39, "missing": 30}
    slips = Counter(r.slip(i) for i, ok in r.right.items() if not ok)
    assert slips["right reaction at B, then A = B"] == 9 and slips["called it symmetrical"] == 7
    # the table in the README and the notes say what the raw replies say
    row = next(x for x in hard.markdown([r]).splitlines() if x.startswith("| gemini"))
    assert row in (RUN.parent.parent / "README.md").read_text()
    notes = (RUN / "NOTES.md").read_text()
    assert all(i[-3:] in notes for i, ok in r.right.items() if not ok)


@pytest.mark.parametrize("folder", sorted(p.parent.name for p in RUN.parent.glob("*-hard/raw.jsonl")))
def test_every_published_run_is_in_the_readme(folder, tmp_path, monkeypatch):
    """Complete, every borderline answer read, and the row in the README is what the raw replies give."""
    monkeypatch.setattr(hard, "_fingerprint", lambda _: json.loads((RUN / "meta.json").read_text())["suite_sha256"])
    monkeypatch.setattr(hard, "render", lambda *_: None)
    r = hard.HardRun(RUN.parent / folder, hard.write_suite(40, 2028, tmp_path))
    assert r.complete and r.borderline == set(r.reviews)
    assert hard.markdown([r]).splitlines()[4] in (RUN.parent.parent / "README.md").read_text()


def test_the_runs_in_words(tmp_path, monkeypatch):
    """The table drawing → words in the README is what the replies give, with every borderline answer read."""
    monkeypatch.setattr(hard, "render", lambda *_: None)
    readme = (RUN.parent.parent / "README.md").read_text()
    drawn, words = hard.write_suite(40, 2028, tmp_path / "a"), hard.write_suite(40, 2028, tmp_path / "b", True)
    folders = sorted(p.parent for p in RUN.parent.glob("*-hard-text/raw.jsonl"))
    assert folders
    for f in folders:
        scores = []
        for folder, suite in ((f.with_name(f.name.removesuffix("-text")), drawn), (f, words)):
            sha = json.loads((folder / "meta.json").read_text())["suite_sha256"]
            monkeypatch.setattr(hard, "_fingerprint", lambda _, sha=sha: sha)
            r = hard.HardRun(folder, suite)
            assert r.complete and r.borderline == set(r.reviews)
            scores.append([sum(ok for i, ok in r.right.items() if r.tasks[i].variant == k) for k in hard.KINDS] + [sum(r.right.values())])
        row = " | ".join(f"{a} → {b}" for a, b in zip(*scores))
        assert f"| {r.name.removesuffix('@default')} | {row} |" in readme


def test_the_runs_with_a_question_mark():
    readme = (RUN.parent.parent / "README.md").read_text()
    folders = sorted(p.parent for p in RUN.parent.glob("*-hard-marked/raw.jsonl"))
    assert len(folders) == 3
    for f in folders:
        stem, n = f.name.removesuffix("-marked"), []
        for name in (stem, f.name, stem + "-text"):
            r = hard.HardRun(f.with_name(name))
            assert r.complete and r.borderline == set(r.reviews)
            n.append(sum(ok for i, ok in r.right.items() if r.tasks[i].variant == "missing"))
        row = next(x for x in readme.splitlines() if x.startswith(f"| {r.name} |") and x.count("|") == 5)
        assert [c.strip().split(",")[0] for c in row.split("|")[2:5]] == [str(x) for x in n]       # the first run of each
        assert not any(hard.HardRun(f).slip(i) == "put the next number into the gap" for i in hard.HardRun(f).right)


def test_the_repeats():
    """Three runs of three models: the numbers in the notes are what the replies give."""
    notes = (RUN.parent / "NOTES-kaggle.md").read_text()
    for m in ("google_gemini-3.5-flash-lite", "openai_gpt-6-luna", "anthropic_claude-haiku-5-5"):
        cells = []
        for end in ("", "-marked"):
            got = []
            for base in (RUN.parent, RUN.parent / "repeats" / "2", RUN.parent / "repeats" / "3"):
                if (f := base / f"{m}-hard{end}").exists():
                    r = hard.HardRun(f)
                    assert r.complete and r.borderline == set(r.reviews)
                    got.append({k: sum(ok for i, ok in r.right.items() if r.tasks[i].variant == k) for k in hard.KINDS} | {"all": sum(r.right.values())})
            cells.append(got)
        plain, marked = cells

        def row(xs, k): return ", ".join(str(x[k]) for x in xs)
        assert f"| {r.name} | {row(plain, 'missing')} | {row(marked, 'missing')} |" in notes
        assert f"| {r.name} | {row(plain, 'all')} | {row(plain, 'almost')} |" in notes


@pytest.mark.parametrize("folder", sorted(p.parent.name for p in (RUN.parent / "missing-only").glob("*-hard/raw.jsonl")))
def test_the_runs_on_the_missing_dimension_only(folder):
    r = hard.HardRun(RUN.parent / "missing-only" / folder)
    assert {r.tasks[i].variant for i in r.rows} == {"missing"} and r.borderline == set(r.reviews)
    assert all(x["parsed"] and not x["truncated"] for x in r.rows.values())


def test_half_a_symmetry_is_recognised():
    """R_B from the figure and R_A = R_B on top: the two reactions no longer add up to the load."""
    for t in by("almost"):
        rb = t.answers[0]
        for a in hard.misreadings(t)["right reaction at B, then A = B"]:
            assert a[0] == rb and 2 * rb != pytest.approx(sum(ld.p for ld in t.loads), rel=1e-3)
