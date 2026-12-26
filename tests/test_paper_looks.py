import json
import types

import numpy as np
import pytest

from evals import holes, paper, plans, run_model

TASKS = paper.build_paper(40, 2032)


def test_every_plate_comes_six_times():
    assert paper.build_paper(40, 2032) == TASKS and len(TASKS) == len({p.id for p in TASKS}) == 240
    for g in (TASKS[i:i + 6] for i in range(0, 240, 6)):
        assert {(p.look, p.kind) for p in g} == {(a, b) for a in paper.LOOKS for b in paper.KINDS}
        assert len({(p.steps, p.at, p.height, p.dia) for p in g}) == 1
    old = {p.steps for p in holes.build_holes(40, 2031)}
    assert len({p.steps for p in TASKS} - old) == 40                # none of the plates of the holes set


def test_every_drawing_fits_the_sheet():
    tallest = max(TASKS, key=lambda p: p.height / p.total)
    for p in (tallest, TASKS[0]):
        assert paper.page(p).shape == (paper.H, paper.W)


@pytest.mark.parametrize("look", paper.LOOKS)
def test_the_number_is_all_that_differs(look):
    """Same turn, light and noise with and without the number."""
    full, gap = (next(p for p in TASKS if p.look == look and p.kind == k) for k in paper.KINDS)
    assert paper.seed_of(full) == paper.seed_of(gap)
    a, b = (np.asarray(paper.wear(paper.page(p), look, paper.seed_of(p)), int) for p in (full, gap))
    ys, xs = np.nonzero(np.abs(a - b).max(axis=2) > 0)
    assert 10 < np.ptp(xs) < 60 and 8 < np.ptp(ys) < 45
    assert a.shape == (*paper.OUT[look][::-1], 3)
    again = np.asarray(paper.wear(paper.page(full), look, paper.seed_of(full)), int)
    assert (a == again).all()


def test_every_sheet_is_in_the_picture_and_worn_differently():
    seen = set()
    for p in TASKS:
        if p.look != "sheet" and p.kind == "full":
            c = paper.corners(p.look, np.random.default_rng(paper.seed_of(p)))
            seen.add(tuple(c))
            w, h = paper.OUT[p.look]
            edge = 25 if p.look == "scan" else 0                   # a scan may lose a few millimetres of empty margin
            assert all(-edge <= x <= w + edge and -edge <= y <= h + edge for x, y in c), p.id
    assert len(seen) == 80


def test_pictures_are_sent_as_what_they_are(tmp_path, monkeypatch):
    suite = paper.write_suite(1, 1, tmp_path)
    lines = [json.loads(x) for x in (suite / "prompts.jsonl").read_text().splitlines()]
    assert len(lines) == 6 and {x["prompt"] for x in lines} == {holes.PROMPT}
    data = (suite / lines[0]["image"]).read_bytes()
    assert run_model.picture_type(data) == "jpeg" and len(data) < 1_000_000
    sent = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setattr(run_model, "_post", lambda url, headers, body: sent.append(json.dumps(body)) or {"content": [], "choices": [{"message": {}}]})
    for f in ("anthropic", "openai"):
        run_model.PROVIDERS[f]("m", 10)("?", data)
        run_model.PROVIDERS[f]("m", 10)("?", b"\x89PNG\r\n")
    assert [("image/jpeg" in s, "image/png" in s) for s in sent] == [(True, False), (False, True)] * 2


def play(tmp_path, name, bad, n=40):
    """A model that puts the next number into the gap on the first `bad[look]` plates."""
    suite = tmp_path / "suite"
    if not suite.exists():
        paper.write_suite(n, 2032, suite, images=False)
        (suite / "images").mkdir()
        for p in paper.build_paper(n, 2032):
            (suite / "images" / f"{p.id}.jpg").write_bytes(p.id.encode())
    tasks = {p.id: p for p in paper.build_paper(n, 2032)}

    def ask(prompt, data):
        p = tasks[data.decode()]
        wrong = p.kind == "gap" and int(p.id.split("-")[1]) <= bad.get(p.look, 0)
        steps = [p.steps[p.at + 1] if wrong and j == p.at else s for j, s in enumerate(p.steps)]
        return run_model.Reply("ANSWER: " + ", ".join(map(str, holes.places(steps))), model=name)
    out = tmp_path / "results" / name.replace("/", "_")
    run_model.run(suite, out, ask, meta={"provider": "x", "model": name}, fmt=holes.FORMAT, parse=holes.parse)
    return out


def test_report_and_verdict(tmp_path):
    for name in plans.SMALL:
        play(tmp_path, name, {"sheet": 2, "photo": 12, "scan": 2})
    runs = plans.load(tmp_path)["paper"]
    r = runs[0]
    assert r.complete and paper.lost(r, "photo")[:2] == pytest.approx((40, 0.3)) and paper.lost(r, "scan")[1] == pytest.approx(0.05) and len(r.rows) == 240
    assert paper.against_sheet(runs, "photo")[:3] == (120, 6, 36) and paper.against_sheet(runs, "scan")[3] == 1
    text = "\n".join(plans.on_paper(runs))
    assert "happens on a photographed sheet:** 36 of 120" in text and "photo: 36 instead of 6 of 120" in text and "more often than" in text
    assert "scan: 6 instead of 6 of 120, p = 1: no difference shown" in text and "hard to read" not in text
    assert "No verdict yet" in plans.on_paper(runs[:2])[-1]
    table = paper.markdown(runs)
    assert "| photo | 40 of 40 (91–100 %) | 28 of 40" in table and "12 of 40 | 0 of 40 |" in table
    assert "A missing dimension on paper" in plans.markdown(plans.load(tmp_path))


def test_a_run_belongs_to_its_own_set(tmp_path):
    with pytest.raises(ValueError, match="not a run on sketchbench-holes"):
        holes.HoleRun(play(tmp_path, "lab/m", {}, n=2))


def test_kaggle(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    from evals import kaggle_run
    asked = []
    monkeypatch.setattr(kaggle_run, "ask_with", lambda llm: lambda prompt, data: asked.append(data[:3]) or run_model.Reply("ANSWER: 1, 2, 3, 4, 5", model=llm.name))
    monkeypatch.setattr(kaggle_run, "_bench", lambda: types.SimpleNamespace(llms={"lab/m": types.SimpleNamespace(name="lab/m")}))
    kaggle_run.compare_paper(["lab/m"], n=1, seed=1, limit=2)
    kaggle_run.compare_paper(["lab/m"], n=1, seed=1)
    assert asked == [b"\xff\xd8\xff"] * 6 and "| lab/m | photo | 0 of 1" in capsys.readouterr().out
