import json
import types
from pathlib import Path

import pytest

from evals import hard, holes, judge, run_model

ITEMS = json.loads(judge.ITEMS.read_text())


def test_verdicts():
    assert judge.parse("so\nVERDICT: YES") == [1.0] and judge.parse("**VERDICT: NO**") == [0.0]
    assert judge.parse("VERDICT: YES\nno, wait\nVERDICT: **NO**.") == [0.0]
    assert judge.parse("YES") is None and judge.parse("VERDICT: maybe") is None and judge.parse("VERDICT: <YES or NO>") == [1.0]


def test_the_stored_replies_have_the_right_label():
    tasks = {t.id: t for t in hard.build_hard(40, 2028)}
    assert len(ITEMS) == 144 and len({x["task"] for x in ITEMS}) == 72
    for bad, good in zip(ITEMS[::2], ITEMS[1::2]):
        assert bad["task"] == good["task"] and not bad["good"] and good["good"]
        for x in (bad, good):
            assert hard._ok(run_model.parse_answer(x["reply"]), list(tasks[x["task"]].answers)) == x["good"]


@pytest.mark.skipif(not Path("results").is_dir(), reason="needs the stored runs")
def test_collect_gives_the_same_replies_again():
    assert judge.beam_items(Path("results")) == ITEMS


def test_the_judge_is_not_told_who_wrote_it_or_whether_it_is_right(tmp_path):
    out = judge.write_suite("beams", tmp_path, ITEMS[:6], images=False)
    rows = [json.loads(x) for x in (out / "prompts.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and set(rows[0]) == {"id", "image", "prompt"}
    assert not any(x["model"] in r["prompt"] or x["task"] in r["prompt"] for x in ITEMS[:6] for r in rows)


def test_kaggle(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    from evals import kaggle_run
    plates = {p.id: p for p in holes.build_holes(3, 2031)}
    wrote = []

    def ask_with(llm):
        def ask(prompt, png):
            assert png
            if "VERDICT" in prompt:
                wrote.append(prompt)
                return run_model.Reply("VERDICT: YES", model=llm.name)
            return run_model.Reply("ANSWER: 1, 2, 3, 4, 5", model=llm.name)
        return ask
    monkeypatch.setattr(kaggle_run, "ask_with", ask_with)
    monkeypatch.setattr(kaggle_run, "_bench", lambda: types.SimpleNamespace(llms={"lab/m": types.SimpleNamespace(name="lab/m")}))
    kaggle_run.compare_judge(["lab/m"], limit=3)
    assert len(wrote) == 3
    kaggle_run.compare_judge(["lab/m"], limit=3, part="plates")          # no replies on plates yet
    assert "run compare_holes first" in capsys.readouterr().out and len(wrote) == 3

    # a first model that is right on the full plates and silent about the clash, except on the last plate
    suite = holes.write_suite(40, 2031, tmp_path / "sketchbench-holes", images=False)
    plates = {p.id: p for p in holes.build_holes(40, 2031)}
    texts = iter([])
    prompts = [json.loads(x)["id"] for x in (suite / "prompts.jsonl").read_text().splitlines()]
    texts = iter([("The chain does not add up to the total.\n" if i == "ho2031-040-clash" else "") + "ANSWER: " + ", ".join(map(str, plates[i].answer)) for i in prompts])
    (suite / "images").mkdir()
    for i in prompts:
        (suite / "images" / f"{i}.png").write_bytes(b"x")
    run_model.run(suite, tmp_path / "results/lab_m-holes", lambda p, png: next(texts), meta={"provider": "kaggle", "model": "lab/m"},
                  fmt=holes.FORMAT, parse=holes.parse)
    kaggle_run.compare_judge(["lab/m"], part="plates")
    r = judge.JudgeRun(tmp_path / "results/lab_m-judge-plates")
    assert r.complete and len(r.key) == 78 and r.share() == (39, 78) and r.share(False) == (0, 39) and r.share(True) == (39, 39)
    assert "ho2031-040-clash" not in {v["task"] for v in r.key.values()}
    assert "| lab/m | plates | 39 of 78 (" in capsys.readouterr().out and (tmp_path / "results.zip").exists()


@pytest.mark.skipif(not Path("results/judge").is_dir(), reason="needs the stored runs")
def test_replies_picked_as_bad_by_mistake_are_left_out():
    luna, sol = (judge.JudgeRun(f"results/judge/openai_{m}-judge-plates") for m in ("gpt-6-luna", "gpt-6.2-sol"))
    assert len(luna.key) == 120 and len(luna.mislabelled) == 32 == len(sol.mislabelled)
    assert luna.share(False) == sol.share(False) == (28, 28) and luna.share(True) == (60, 60) and sol.share(True) == (51, 60)
