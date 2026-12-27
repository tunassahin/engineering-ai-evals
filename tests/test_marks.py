import itertools
import json

import numpy as np
import pytest

from evals import holes, marks, run_model
from evals.paper import _font

PLATES, BEAMS = marks.build_plates(40, 2034), marks.build_beams(40, 2035)


def test_the_set():
    assert len(PLATES) == 160 and len(BEAMS) == 120
    for g in (PLATES[i:i + 4] for i in range(0, 160, 4)):
        assert [p.kind for p in g] == list(marks.KINDS) and len({(p.steps, p.at) for p in g}) == 1
        assert all(p.shown[p.at] == "" and p.total - sum(int(s) for s in p.shown if s) == p.steps[p.at] for p in g)
    for g in (BEAMS[i:i + 3] for i in range(0, 120, 3)):
        assert [k for k, _ in g] == list(marks.KINDS[:3]) and len({(t.loads, t.blank) for _, t in g}) == 1


def test_no_drawing_was_used_before():
    from evals import hard, paper
    old = {p.steps for p in holes.build_holes(40, 2031)} | {p.steps for p in paper.build_paper(40, 2032)}
    assert not old & {p.steps for p in PLATES}
    seen = {(t.span, t.loads) for s in (2028, 2030) for t in hard.build_hard(40, s)}
    assert not seen & {(t.span, t.loads) for _, t in BEAMS}


def ink(fig, base=None, scale=6):
    fig.set_dpi(100 * scale)
    fig.canvas.draw()
    a = 255.0 - np.asarray(fig.canvas.buffer_rgba())[..., :3].mean(axis=2)
    return a if base is None else a - base


def test_the_two_marks_have_the_same_ink_size_and_place():
    import matplotlib.pyplot as plt
    p, (_, t) = PLATES[0], BEAMS[0]
    with _font():
        for draw in (lambda k: marks.draw_plate(holes.replace(p, kind=k)), lambda k: marks.draw_beam(t, k)):
            base, got = ink(draw("gap")), {}
            for k in ("question", "shape"):
                d = ink(draw(k), base)
                ys, xs = np.nonzero(d > 60)
                got[k] = (d.sum(), xs.min(), xs.max(), ys.min(), ys.max())
            q, s = got["question"], got["shape"]
            assert s[0] == pytest.approx(q[0], rel=0.02)
            assert all(abs(a - b) <= 3 for a, b in zip(q[1:], s[1:]))          # half a pixel of the real picture
            plt.close("all")


def test_marks_touch_nothing():
    """Where a mark goes there is nothing on the drawing without it."""
    import matplotlib.pyplot as plt
    with _font():
        for g in (PLATES[i:i + 4] for i in range(0, 160, 4)):
            base = ink(marks.draw_plate(g[0]), scale=1)
            for p in g[1:]:
                ys, xs = np.nonzero(np.abs(ink(marks.draw_plate(p), base, 1)) > 0)
                assert len(xs) and base[ys.min() - 1:ys.max() + 2, xs.min() - 1:xs.max() + 2].max() == 0, p.id
            plt.close("all")
        for g in (BEAMS[i:i + 3] for i in range(0, 120, 3)):
            base = ink(marks.draw_beam(g[0][1], "gap"), scale=1)
            for k, t in g[1:]:
                ys, xs = np.nonzero(np.abs(ink(marks.draw_beam(t, k), base, 1)) > 0)
                assert len(xs) and base[ys.min() - 1:ys.max() + 2, xs.min() - 1:xs.max() + 2].max() == 0, t.id
            plt.close("all")


def test_no_hints_reach_the_model(tmp_path):
    for name, s in marks.PARTS.items():
        rows = [json.loads(x) for x in (s.write(2, 1, tmp_path / name) / "prompts.jsonl").read_text().splitlines()]
        assert len({x["prompt"] for x in rows}) == 1 and len(rows) == 2 * len(s.KINDS)
        assert "missing" not in rows[0]["prompt"] and "?" not in rows[0]["prompt"]


def run(tmp_path, part, misled, n=40):
    """A run in which the model puts the next number into the gap on the first `misled[kind]` drawings of a kind."""
    s = marks.PARTS[part]
    suite = s.write(n, s.SEED, tmp_path / f"s-{part}", images=False)
    todo = {}
    for t in (marks.build_plates(n, s.SEED) if part == "plates" else [t for _, t in marks.build_beams(n, s.SEED)]):
        head, kind = t.id.rsplit("-", 1)
        bad = int(head[-3:]) <= misled.get(kind, 0)
        if part == "plates":
            st = [*t.steps[:t.at], t.steps[t.at + 1], *t.steps[t.at + 1:]]
            todo[t.id] = "ANSWER: " + ", ".join(map(str, holes.places(st) if bad else t.answer))
        else:
            todo[t.id] = "ANSWER: " + ", ".join(f"{a * (1.5 if bad else 1):.6f}" for a in t.answers)
    out = tmp_path / f"r-{part}"
    out.mkdir()
    (out / "raw.jsonl").write_text("".join(json.dumps({"id": i, "reply": r}) + "\n" for i, r in todo.items()))
    (out / "meta.json").write_text(json.dumps({"model": "lab/m", "suite_sha256": run_model._fingerprint(suite), "suite_meta": json.loads((suite / "key.json").read_text())["meta"]}))
    r = s(out)
    assert r.complete and s(out, suite).rows == r.rows
    return r


@pytest.mark.parametrize("plates, beams, says", [
    ({"gap": 30, "far": 30}, {"gap": 12}, ["A mark in the gap is enough", "elsewhere on the sheet is not shown", "both marks help"]),
    ({"gap": 30, "far": 30, "shape": 30}, {"gap": 12, "shape": 12}, ["helps more than a meaningless shape**; the shape is not shown", "for the shape it is not shown"]),
    ({"gap": 30, "far": 5, "shape": 12}, {}, ["but the shape helps too", "elsewhere on the sheet helps too", "no mark is shown"]),
    ({"gap": 30, "shape": 4}, {"gap": 12}, ["Whether the question mark does more is open"]),
    ({"gap": 30, "question": 12}, {"gap": 12}, ["The meaningless shape helps more"]),
    ({"gap": 4}, {"gap": 12}, ["did not come back"]),
])
def test_verdicts(tmp_path, plates, beams, says):
    runs = [run(tmp_path, "plates", plates), run(tmp_path, "beams", beams)]
    text = marks.markdown(runs)
    for x in says:
        assert x in text
    assert marks.markdown(runs[:1]).endswith("both parts have to be complete.")


def test_holm():
    assert marks.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_kaggle(tmp_path, monkeypatch, capsys):
    from evals import kaggle_run
    llm = type("L", (), {"name": "lab/m"})()
    monkeypatch.setattr(kaggle_run, "_bench", lambda: type("B", (), {"llms": {"lab/m": llm}}))
    monkeypatch.setattr(kaggle_run, "ask_with", lambda llm: lambda prompt, png: run_model.Reply("ANSWER: 1, 2", model="lab/m"))
    kaggle_run.compare_marks(["lab/m"], n=2, folder=tmp_path, workers=1)
    assert "8 of 8 answered" in (got := capsys.readouterr().out) and "6 of 6 answered" in got and "by the plan" in got
    assert (tmp_path / "results.zip").exists()


def test_all_kinds_of_pairs_are_paired(tmp_path):
    r = run(tmp_path, "plates", {"gap": 10, "shape": 3})
    for a, b in itertools.combinations(marks.KINDS, 2):
        assert marks.against(r, a, b)[0] == 40
    assert marks.against(r, "question", "gap")[1:3] == (10, 0)
