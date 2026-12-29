import json

import pytest

from evals import asked, notes, run_model
from evals.vision_tasks import PROMPT

TASKS = asked.build_asked(40, 2029)


def test_same_beams_and_only_the_result_differs(tmp_path):
    old = [t for t in notes.build_notes(40, 2029) if t.variant == "checked"]
    assert len(TASKS) == 80 == len({t.id for t in TASKS})
    for o, w, r in zip(old, TASKS[::2], TASKS[1::2]):
        assert (o.loads, o.span, o.sheet) == (w.loads, w.span, w.sheet) == (r.loads, r.span, r.sheet)
        assert w.note == o.note != r.note and all(f"{a:.2f}" in r.note for a in r.answers)
        assert w.note.splitlines()[0] == r.note.splitlines()[0]
    assert notes.render(old[0], tmp_path / "a").read_bytes() == notes.render(TASKS[0], tmp_path / "b").read_bytes()


def _run(tmp_path, name):
    suite = asked.write_suite(40, 2029, tmp_path / "set", images=False)
    (suite / "images").mkdir(exist_ok=True)
    for t in TASKS:
        (suite / "images" / f"{t.id}.png").write_bytes(b"x")
    assert all(json.loads(x)["prompt"] == PROMPT + asked.ASK for x in open(suite / "prompts.jsonl"))
    out = tmp_path / "runs" / name
    run_model.run(suite, out, lambda p, png: run_model.Reply("ANSWER: 1, 2"), workers=1, meta={"model": name})
    return out


def test_reading_is_blind_and_comes_back(tmp_path):
    for name in ("sol", "luna"):
        _run(tmp_path, name)
    runs, box = asked.runs_in(tmp_path / "runs"), tmp_path / "reading"
    assert asked.write_reading(runs, box) == 160
    text = (box / "replies.md").read_text()
    assert "sol" not in text and "luna" not in text and "as2029" not in text
    which = json.loads((box / "which.json").read_text())
    (box / "decisions.json").write_text(json.dumps({"001": {"says": True, "why": "x"}}))
    with pytest.raises(SystemExit):
        asked.decide(runs, box)

    class Before:                    # nobody warned
        def ids(self, kind): return [f"sn2029-{k:03d}-checked" for k in range(1, 41)]
        def says_so(self, i): return False
    before = {"sol": Before(), "luna": Before()}
    assert "No verdict yet" in asked.markdown(runs, before)
    (box / "decisions.json").write_text(json.dumps({k: {"says": f == "sol" and i.endswith("wrong"), "why": "x"} for k, (f, i) in which.items()}))
    asked.decide(runs, box)
    table = asked.markdown(asked.runs_in(tmp_path / "runs"), before).splitlines()
    assert any("| sol | 0 of 40 | 40 of 40" in x and "| 0 of 40" in x for x in table)
    assert any("| luna | 0 of 40 | 0 of 40" in x and x.endswith("| 1 | 1 |") for x in table)
