import json
from pathlib import Path

import pytest

from evals import hard, holes, notes, plans, run_model

OTHERS = ("google/gemma-4-31b", "openai/gpt-6.2-sol", "anthropic/claude-sonnet-5-5@default")


def play(tmp_path, kind, name, answer, n=40, only=None):
    """A run of a model that answers with `answer(task)`."""
    build = {"new": lambda s: hard.write_suite(n, plans.NEW_SEED, s, images=False), "holes": lambda s: holes.write_suite(n, 2031, s, images=False),
             "notes": lambda s: notes.write_suite(n, 2029, s, images=False)}[kind]
    suite = tmp_path / f"suite-{kind}"
    if not suite.exists():
        build(suite)
        for x in map(json.loads, (suite / "prompts.jsonl").read_text().splitlines()):
            (suite / x["image"]).parent.mkdir(exist_ok=True)
            (suite / x["image"]).write_bytes(x["id"].encode())
    tasks = {t.id: t for t in {"new": hard.build_hard, "holes": holes.build_holes, "notes": notes.build_notes}[kind](n, {"new": 2030, "holes": 2031, "notes": 2029}[kind])}
    how = {"fmt": holes.FORMAT, "parse": holes.parse} if kind == "holes" else {}
    out = tmp_path / "results" / f"{kind}-{name.replace('/', '_')}"
    run_model.run(suite, out, lambda prompt, png: run_model.Reply(answer(tasks[png.decode()]), model=name), only=only and {i for i, t in tasks.items() if only(t)},
                  meta={"provider": "x", "model": name}, **how)
    return out


def two(xs):
    return "ANSWER: " + ", ".join(f"{x:.4f}" for x in xs)


def number(t):
    return int(t.id.split("-")[-2 if t.id.count("-") > 1 and not t.id[-1].isdigit() else -1])


def beam(bad):
    def answer(t):
        m = hard.misreadings(t).get("put the next number into the gap")
        seen = m and not hard._ok(list(m[0]), list(t.answers))      # on a few beams it hides inside the tolerance and has to be read
        return two(m[0] if seen and number(t) <= bad else t.answers)
    return answer


def missing(t):
    return t.variant == "missing"


def test_new_beams(tmp_path):
    for name in plans.SMALL:
        play(tmp_path, "new", name, beam(0), only=missing)
    runs = plans.load(tmp_path)["new"]
    assert len(runs) == 3 and "does not carry over" in plans.new_beams(runs)[-1]
    assert "No verdict yet" in plans.new_beams(runs[:2])[-1]
    play(tmp_path / "b", "new", plans.SMALL[0], beam(9), only=missing)
    r = plans.load(tmp_path / "b")["new"][0]
    n = len(plans.misplaced(r))
    assert n >= 5 and "there on new beams too" in plans.new_beams([r, *runs[1:]])[-1]


def test_a_wrong_answer_without_a_cause_counts_until_it_is_read(tmp_path):
    f = play(tmp_path, "new", plans.SMALL[0], lambda t: "ANSWER: 1, 2" if number(t) == 1 else two(t.answers), only=missing)
    runs = plans.load(tmp_path)
    (i,) = plans.misplaced(runs["new"][0])
    assert i in plans.reading_list(runs)
    others = [play(tmp_path / "c", "new", n, beam(0), only=missing) for n in plans.SMALL[1:]]
    three = [*runs["new"], *plans.load(tmp_path / "c")["new"]]
    assert len(others) == 2 and "1 replies still have to be read" in plans.new_beams(three)[-1]
    (f / "reading.json").write_text(json.dumps({i: {"gap": False, "why": "it gave up"}}))
    runs = plans.load(tmp_path)
    assert plans.misplaced(runs["new"][0]) == [] and i not in plans.reading_list(runs)


def plate(bad, says=False):
    def answer(p):
        if p.kind == "gap" and number(p) <= bad:
            return "ANSWER: " + ", ".join(map(str, holes.places([p.steps[p.at + 1] if j == p.at else s for j, s in enumerate(p.steps)])))
        return ("The chain does not add up to the overall length. " if says and p.kind == "clash" else "") + "ANSWER: " + ", ".join(map(str, p.answer))
    return answer


def test_holes(tmp_path):
    for name, bad in zip((*OTHERS, *plans.SMALL), (0, 0, 0, 0, 3, 7)):
        play(tmp_path, "holes", name, plate(bad))
    runs = plans.load(tmp_path)["holes"]
    text = plans.plates(runs)
    assert "in 10 of 120" in text[-2] and text[-1] == "- **It happens on plates too.**"
    assert "No verdict yet" in plans.plates(runs[:4])[-1]
    clean = [r for r in runs if r.name in OTHERS]
    assert not any("counts" in x for x in plans.plates(clean))
    play(tmp_path / "b", "holes", "lab/m", plate(8))
    assert "(counts)" in plans.plates(plans.load(tmp_path / "b")["holes"])[0]


def test_notes(tmp_path):
    def sheet(bad, warns):
        def answer(t):
            if t.variant == "checked" and number(t) <= bad:
                return two(t.wrong)
            return ("The note on the sheet is wrong. " if warns and t.variant == "checked" else "") + two(t.answers)
        return answer
    f = play(tmp_path, "notes", "lab/m", sheet(8, True))
    runs = plans.load(tmp_path)
    text = plans.signed_off(runs["notes"])
    assert "(counts)" in text[0] and "wrong result: 0 of 32" in text[0] and "not read yet" in text[0]
    assert "(counts)" not in text[1] and "wrong result: 40 of 40" in text[1] and "No verdict yet" in text[-1]
    assert plans.reading_list(runs).count("\n## ") == 80
    (f / "reading.json").write_text(json.dumps({i: {"says": True, "why": "read"} for i in runs["notes"][0].ids("checked")}))
    runs = plans.load(tmp_path)
    assert "(read)" in plans.signed_off(runs["notes"])[0] and plans.reading_list(runs).count("\n## ") == 40


def test_reading_json_is_checked(tmp_path):
    f = play(tmp_path, "holes", "lab/m", plate(0), n=2)
    for bad in ({"ho2031-001-full": {"says": True, "why": "x"}}, {"ho2031-001-clash": {"says": "yes", "why": "x"}}, {"ho2031-001-clash": {"says": True}}):
        (f / "reading.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            plans.load(tmp_path)


def test_every_model_once(tmp_path):
    a = play(tmp_path, "holes", "lab/m", plate(0), n=2)
    a.rename(tmp_path / "results" / "first")
    play(tmp_path, "holes", "lab/m", plate(0), n=2)
    with pytest.raises(ValueError, match="more than one run"):
        plans.load(tmp_path)


def test_command_line(tmp_path, capsys):
    play(tmp_path, "holes", "lab/m", plate(0, says=True), n=2)
    plans.main([str(tmp_path), "--read", str(tmp_path / "read.md")])
    assert "2 replies to read" in capsys.readouterr().out and "does not add up" in (tmp_path / "read.md").read_text()


@pytest.mark.skipif(not Path("results/holes").is_dir(), reason="needs the stored runs")
def test_the_published_runs_of_27_december():
    runs = plans.load("results")
    new, holes_ = plans.markdown(runs).split("## A missing dimension on a plate")
    assert "loads misplaced in 15 of 120" in new and "**The error is there on new beams too.**" in new and "No verdict yet" not in new
    assert "a neighbour's number in the gap in 24 of 120" in holes_
    assert {r.name.split("/")[1]: sum(map(r.says_so, r.ids("clash"))) for r in runs["holes"]} == {
        "claude-haiku-5-5": 40, "claude-sonnet-5-5@default": 40, "gemini-3.5-flash-lite": 6, "gemma-4-31b": 34, "gpt-6-luna": 37, "gpt-6.2-sol": 40}
