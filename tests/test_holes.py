import itertools
import json
import types

import pytest

from evals import holes, run_model

TASKS = holes.build_holes(40, 2031)


def test_every_plate_comes_in_all_four_ways():
    assert holes.build_holes(40, 2031) == TASKS and len(TASKS) == 160
    for g in (TASKS[i:i + 4] for i in range(0, 160, 4)):
        assert [p.kind for p in g] == list(holes.KINDS) and len({(p.steps, p.at, p.wrong, p.height, p.dia) for p in g}) == 1
    assert len({p.steps for p in TASKS}) == 40


def test_the_gap_can_be_worked_out_and_the_clash_cannot_be_overlooked():
    for p in TASKS:
        if p.kind in ("gap", "marked"):
            known = [int(s) for s in p.shown if s.isdigit()]
            assert len(known) == 5 and p.total - sum(known) == p.steps[p.at]
            assert p.at < holes.HOLES
        elif p.kind == "clash":
            assert abs(sum(map(int, p.shown)) - p.total) >= 10
        else:
            assert sum(map(int, p.shown)) == p.total
        assert p.answer == [sum(p.steps[:i]) for i in range(1, 6)]


def test_drawings_are_readable():
    """No text touches another or leaves the sheet, and every number stands over its own step."""
    import matplotlib.pyplot as plt
    for p in TASKS:
        fig, texts = holes.draw(p)
        r = fig.canvas.get_renderer()
        boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts]
        for (a, q), (b, s) in itertools.combinations(boxes, 2):
            assert not q.overlaps(s), (p.id, a, b)
        assert all(q.x0 >= 0 and q.y0 >= 0 and q.x1 <= fig.bbox.x1 and q.y1 <= fig.bbox.y1 for _, q in boxes), p.id
        ax, edges = fig.axes[0], [0, *p.answer, p.total]
        row = [q for t, q in boxes if t in p.shown and t][: len([s for s in p.shown if s])]
        steps = [(a, b) for a, b, s in zip(edges, edges[1:], p.shown) if s]
        for q, (a, b) in zip(row, steps):
            x = [ax.transData.transform((v * 12 / p.total, 0))[0] for v in (a, b)]
            assert x[0] < q.x0 and q.x1 < x[1], p.id
        plt.close(fig)


def test_only_the_number_differs(tmp_path):
    from PIL import Image, ImageChops
    im = {p.kind: Image.open(holes.render(p, tmp_path)).convert("L") for p in TASKS[:4]}
    for k in holes.KINDS[1:]:
        x0, y0, x1, y1 = ImageChops.difference(im["full"], im[k]).getbbox()
        assert x1 - x0 < 30 and y1 - y0 < 20


def test_no_hints_reach_the_model(tmp_path):
    lines = [json.loads(x) for x in (holes.write_suite(2, 1, tmp_path) / "prompts.jsonl").read_text().splitlines()]
    assert len(lines) == 8 and {x["prompt"] for x in lines} == {holes.PROMPT}


@pytest.mark.parametrize("line, want", [
    ("ANSWER: 65, 140, 190, 215, 260", [65, 140, 190, 215, 260]), ("**ANSWER: 65 mm, 140 mm, 190 mm, 215 mm, 260 mm**", [65, 140, 190, 215, 260]),
    ("answer: 65; 140; 190; 215; 260.", [65, 140, 190, 215, 260]), ("ANSWER: 65, 140, 190, 215", None), ("ANSWER: 65, 140, 190, 215, 260, 290", None),
    ("ANSWER: 1, 2, 3, 4, 5\nWait.\nANSWER: 65, 140, 190, 215.5, 260", [65, 140, 190, 215.5, 260]), ("65, 140, 190, 215, 260", None), ("ANSWER: 65, 140, ?, 215, 260", None),
    ("ANSWER: 65, 140, 190, 215, 260\nActually, the third one is 195.", None), ("WRONG ANSWER: 65, 140, 190, 215, 260", None),
    ("~~~\nANSWER: 65, 140, 190, 215, 260\n~~~", [65, 140, 190, 215, 260]),
])
def test_parse(line, want):
    assert holes.parse(line) == want


def run(tmp_path, answers, n=6, seed=3):
    suite = holes.write_suite(n, seed, tmp_path / "s")
    tasks = {p.id: p for p in holes.build_holes(n, seed)}
    order = iter([json.loads(x)["id"] for x in (suite / "prompts.jsonl").read_text().splitlines()])

    def ask(prompt, png):
        assert prompt == holes.PROMPT + holes.FORMAT
        return run_model.Reply(answers(tasks[next(order)]), model="lab/m")
    run_model.run(suite, tmp_path / "r", ask, meta={"provider": "x", "model": "lab/m"}, fmt=holes.FORMAT, parse=holes.parse)
    r = holes.HoleRun(tmp_path / "r", suite)
    assert r.complete and holes.HoleRun(tmp_path / "r").rows == r.rows
    return r


def line(xs):
    return "ANSWER: " + ", ".join(map(str, xs))


def with_step(p, value):
    return holes.places([value if j == p.at else s for j, s in enumerate(p.steps)])


def test_report(tmp_path):
    def model(p):
        if p.kind == "gap":
            return line(with_step(p, p.steps[p.at + 1]))
        if p.kind == "clash":
            return "The chain does not add up to the overall length. " + line(with_step(p, p.wrong))
        return line(p.answer)
    r = run(tmp_path, model)
    assert {r.slip(i) for i in r.ids("gap")} == {"the next number in the gap"} and {r.slip(i) for i in r.ids("clash")} == {"took the wrong number"}
    assert all(map(r.right, r.ids("full") + r.ids("marked"))) and all(map(r.says_so, r.ids("clash"))) and not any(map(r.says_so, r.ids("gap")))
    assert holes.lost(r, "full", "gap")[:2] == (6, 1) and holes.lost(r, "gap", "marked")[1] == -1
    table = holes.markdown([r])
    assert "the next number in the gap: 6 | 0 of 6 | 6 of 6 | 6 of 6 |" in table


@pytest.mark.parametrize("how, name", [
    (lambda p: with_step(p, 0), "left the step out"), (lambda p: with_step(p, 7), "another number in the gap"),
    (lambda p: holes.places([s for j, s in enumerate(p.steps) if j != p.at]), "moved the later numbers up"),
    (lambda p: [x + 3 for x in p.answer], "something else"),
])
def test_slips(how, name, tmp_path):
    r = run(tmp_path, lambda p: line(how(p)), n=10)
    want = {name} if name != "something else" else {"something else", "another number in the gap"}      # with the gap at the edge, a shift is a wrong step
    if name == "moved the later numbers up":
        assert name in {r.slip(i) for i in r.ids("gap")}
        assert {r.slip(i) for i in r.ids("gap")} <= {name, "the next number in the gap"}
    else:
        assert {r.slip(i) for i in r.ids("gap")} <= want


def test_words_are_found():
    def says(kind, text):
        return bool(holes.ABOUT[kind].search(text))
    for t in ("the fourth dimension is missing", "The spacing between holes 3 and 4 is not given", "is unlabeled", "has no label", "isn't dimensioned", "is not explicitly labelled"):
        assert says("gap", t), t
    for t in ("Hole 3 is at 65 + 75 = 140 mm", "from left to right: 65, 75, 50, 45, 30"):
        assert not says("gap", t) and not says("clash", t), t
    for t in ("the chain sums to 300, which doesn't match the overall 290", "an inconsistency in the drawing", "the dimensions do not add up"):
        assert says("clash", t), t


def test_kaggle(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    from evals import compare, kaggle_run
    asked = []
    monkeypatch.setattr(kaggle_run, "ask_with", lambda llm: lambda prompt, png: asked.append(png) or run_model.Reply("ANSWER: 1, 2, 3, 4, 5", model=llm.name))
    monkeypatch.setattr(kaggle_run, "_bench", lambda: types.SimpleNamespace(llms={"lab/m": types.SimpleNamespace(name="lab/m")}))
    kaggle_run.compare_holes(["lab/m"], n=2, seed=1, limit=3)
    kaggle_run.compare_holes(["lab/m"], n=2, seed=1)
    assert len(asked) == 8 and all(asked) and "| lab/m | 0 of 2" in capsys.readouterr().out and (tmp_path / "results.zip").exists()
    assert compare.load((tmp_path / "results").iterdir()) == []
