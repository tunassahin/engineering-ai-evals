import json

import pytest

from evals import run_model, sketchbench, vision_tasks


def test_suite_is_deterministic_and_grouped():
    a, b = sketchbench.build_suite(20, 11), sketchbench.build_suite(20, 11)
    assert [t.answers for t in a] == [t.answers for t in b]
    assert [t.variant for t in a[:3]] == ["original", "perturbed", "distractor"]
    assert len({t.id for t in a}) == 60
    assert sketchbench.build_suite(20, 12)[0].answers != a[0].answers or \
        sketchbench.build_suite(20, 12)[3].answers != a[3].answers


def test_every_variant_obeys_statics_and_its_contract():
    tasks = sketchbench.build_suite(60, 5)
    for orig, pert, dist in zip(tasks[0::3], tasks[1::3], tasks[2::3]):
        for t in (orig, pert, dist):
            assert t.reaction_a + t.reaction_b == pytest.approx(sum(ld.p for ld in t.loads))
            assert t.moment_at(t.span) == pytest.approx(0.0, abs=1e-9)
        # perturbed: both answers move by more than 10 %
        assert all(abs(p - o) > 0.10 * abs(o) for p, o in zip(pert.answers, orig.answers))
        # distractor: same beam, same answers, extra facts in the figure only
        assert dist.loads == orig.loads and dist.answers == orig.answers
        assert dist.note and "GPa" in dist.note and "kN" not in dist.note
        assert not orig.note and not pert.note


def test_no_beam_appears_twice():
    """The first version had four repeated figures among the 300 of the public dev set."""
    for n, seed in ((100, 2027), (100, 1), (300, 5)):
        beams = [(t.span, t.loads) for t in sketchbench.build_suite(n, seed) if t.variant != "distractor"]
        assert len(set(beams)) == 2 * n


def test_written_suite_hides_answers_and_variants(tmp_path):
    out = sketchbench.write_suite(4, 3, tmp_path / "s")
    rows = [json.loads(line) for line in (out / "prompts.jsonl").read_text().splitlines()]
    assert len(rows) == 12
    assert all(set(r) == {"id", "image", "prompt"} for r in rows)
    assert all((out / r["image"]).read_bytes()[:4] == b"\x89PNG" for r in rows)
    assert [r["id"] for r in rows] != sorted(r["id"] for r in rows)   # shuffled
    key = json.loads((out / "key.json").read_text())
    assert key["meta"]["tasks"] == 12 and len(key["key"]) == 12


def test_grading_and_gap_metrics(tmp_path):
    out = sketchbench.write_suite(10, 9, tmp_path / "s", render_images=False)
    key = json.loads((out / "key.json").read_text())
    perfect = {k: v["answers"] for k, v in key["key"].items()}
    s = sketchbench.grade_suite(key, perfect)
    assert s["overall"] == 1.0 and s["perturbation_gap"] == 0.0 and s["answered"] == 30

    # reads only the originals, answers every twin as if it were the original
    lazy = {k: key["key"][k.rsplit("-", 1)[0] if k.endswith(("-p", "-d")) else k]["answers"]
            for k in key["key"]}
    s = sketchbench.grade_suite(key, lazy)
    assert s["acc_perturbed"] == 0.0 and s["perturbation_gap"] == 1.0
    assert s["distractor_drop"] == 0.0        # distractors share the original answer

    # within 2 % passes, missing or malformed fails, nothing raises
    nudged = {k: [x * 1.015 for x in v] for k, v in perfect.items()}
    assert sketchbench.grade_suite(key, nudged)["overall"] == 1.0
    junk = {k: "12, 30" for k in perfect} | {next(iter(perfect)): [1, None]}
    assert sketchbench.grade_suite(key, junk)["overall"] == 0.0
    assert sketchbench.grade_suite(key, {})["answered"] == 0


def test_report_table(tmp_path):
    out = sketchbench.write_suite(3, 1, tmp_path / "s", render_images=False)
    key = json.loads((out / "key.json").read_text())
    perfect = {k: v["answers"] for k, v in key["key"].items()}
    table = sketchbench.report(key, {"reference": perfect, "empty": {}})
    lines = table.splitlines()
    assert "seed 1" in lines[0] and lines[4].startswith("| reference | 100.0 %")
    assert "| empty |" in lines[5] and "0/9" in lines[5]


@pytest.mark.parametrize("reply, expected", [
    ("R_B = 9.17 kN ...\nANSWER: 9.17, 22.92", [9.17, 22.92]),
    ("**ANSWER:** 9.17 kN, 22.9", [9.17, 22.9]),
    ("answer: -1.5e1; 3", [-15.0, 3.0]),
    ("ANSWER: 1, 2\nwait, corrected:\nANSWER: 3, 4", [3.0, 4.0]),
    ("R_B is about 9.17 kN and M is 22.9 kN*m", None),
    ("ANSWER: 9.17", None),
    ("ANSWER: 9.17 kN, 22.9 kN·m.", [9.17, 22.9]),
    ("ANSWER: 11,5; 22,75", None),                       # decimal commas: not 11 and 5
    ("ANSWER: 9.17, 22900 N·m", None),                   # another unit than the one asked for
    ("ANSWER: 3, 4\nno, wait\nANSWER: about 5 and 6", None),
    ("ANSWER: 25.333…, 26", [25.333, 26.0]),             # a real reply, first counted as no answer
    ("ANSWER: 25.333... kN, 26.0… kN·m", [25.333, 26.0]),
    ("ANSWER: 25, …", None),
    ("ANSWER: 6, 12\nActually, my final answer is 8, 15.", None),   # it changed its mind
    ("```\nANSWER: 6, 12\n```\n", [6.0, 12.0]),
    ("~~~\nANSWER: 6, 12\n~~~", [6.0, 12.0]),
    ("## **ANSWER: 6, 12**", [6.0, 12.0]),
    ("WRONG ANSWER: 6, 12", None),
    ("**Wrong** ANSWER: 6, 12", None),
    ("The largest moment is 12 kN·m. ANSWER: 6, 12", [6.0, 12.0]),
    ("ANSWER: 6,\n12", None),
])
def test_parse_answer(reply, expected):
    assert run_model.parse_answer(reply) == expected


def test_runner_resumes_and_keeps_raw_replies(tmp_path):
    suite = sketchbench.write_suite(2, 4, tmp_path / "s")
    key = json.loads((suite / "key.json").read_text())["key"]
    calls = []

    def oracle(prompt, png):
        assert png[:4] == b"\x89PNG" and "ANSWER:" in prompt
        assert vision_tasks.PROMPT in prompt
        calls.append(1)
        return "no idea" if len(calls) == 1 else "ANSWER: 1.0, 2.0"

    out = tmp_path / "r"
    run_model.run(suite, out, oracle, limit=2)
    assert len(calls) == 2 and len(json.loads((out / "answers.json").read_text())) == 1
    run_model.run(suite, out, oracle)            # resumes: only the 4 left
    assert len(calls) == 6
    raw = [json.loads(line) for line in (out / "raw.jsonl").read_text().splitlines()]
    assert len(raw) == 6 and raw[0]["parsed"] is None
    assert set(json.loads((out / "answers.json").read_text())) <= set(key)
    assert json.loads((out / "meta.json").read_text())["suite_meta"]["seed"] == 4


def test_runner_survives_a_half_written_record(tmp_path):
    """A run killed while writing leaves a broken last line in raw.jsonl, or a raw reply
    that never reached answers.json. Neither may lose an answer or skip a task."""
    suite, out = tmp_path / "s", tmp_path / "r"
    sketchbench.write_suite(2, 5, suite, render_images=False)
    (suite / "images").mkdir(exist_ok=True)
    for line in (suite / "prompts.jsonl").read_text().splitlines():
        (suite / json.loads(line)["image"]).write_bytes(b"png")
    calls = []

    def ask(prompt, png):
        calls.append(1)
        return "ANSWER: 1, 2"

    run_model.run(suite, out, ask, limit=3)
    (out / "answers.json").write_text("{}")                       # killed before this write
    with open(out / "raw.jsonl", "a") as f:
        f.write('{"id": "sb5-00')                                 # killed halfway through a line
    answers = run_model.run(suite, out, ask)
    assert len(answers) == 6 and len(calls) == 6
    assert len((out / "raw.jsonl").read_text().splitlines()) == 6


def test_dropped_connections_are_retried(monkeypatch):
    tries = []

    class Reply:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, *a): return b'{"ok": 1}'

    def urlopen(req, timeout):
        tries.append(1)
        if len(tries) == 1:
            raise run_model.urllib.error.URLError("connection reset")
        if len(tries) == 2:
            raise TimeoutError("read timed out")
        return Reply()

    monkeypatch.setattr(run_model.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(run_model.time, "sleep", lambda s: None)
    assert run_model._post("https://example.invalid", {}, {}) == {"ok": 1}
    assert len(tries) == 3


def test_tolerance_is_the_same_above_and_below():
    assert sketchbench._ok([102.0, 98.0], [100, 100]) and sketchbench._ok([-98.0], [-100])
    assert not sketchbench._ok([102.03], [100]) and not sketchbench._ok([97.97], [100])
    assert not sketchbench._ok([float("nan")], [100]) and not sketchbench._ok([float("inf")], [100])
