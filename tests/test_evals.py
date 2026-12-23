import json

import pytest

from evals import grade, text_tasks, vision_tasks


# ---------- text tasks: ground truth matches independent hand calculations ----------
@pytest.mark.parametrize("task_id, expected", [
    ("bolt-torque-m12", 87.97),        # At = 84.27 mm^2, Fi = 36.66 kN
    ("shaft-min-diameter", 18.41),     # T = 74.6 N*m, sqrt(4*80^2 + 3*74.6^2) = 205.8
    ("pin-fin-heat-rate", 2.227),      # mL = 0.759, tanh = 0.6405
    ("vessel-wall-thickness", 9.6),    # t = p r / (Sy / n) = 2 * 400 / 83.3
    ("cantilever-first-mode", 25.70),
])
def test_text_ground_truth(task_id, expected):
    assert text_tasks.by_id(task_id).answer == pytest.approx(expected, rel=1e-3)


def test_every_text_task_has_rubric_and_unit():
    for t in text_tasks.TASKS:
        assert len(t.rubric) >= 3 and t.unit
        assert str(round(t.answer, 2)) not in t.prompt   # answer never leaks


# ---------- vision tasks ----------
def test_statics_single_central_load():
    t = vision_tasks.BeamTask("x", 4.0, (vision_tasks.Load(12.0, 2.0),), "original")
    assert t.reaction_b == pytest.approx(6.0)
    assert t.max_moment == pytest.approx(12.0)          # PL / 4


def test_equilibrium_holds_for_all_tasks():
    for t in vision_tasks.build():
        total = sum(ld.p for ld in t.loads)
        assert t.reaction_a + t.reaction_b == pytest.approx(total)
        assert t.moment_at(t.span) == pytest.approx(0.0, abs=1e-9)


def test_build_is_deterministic_and_perturbation_changes_answer():
    a, b = vision_tasks.build(), vision_tasks.build()
    assert [t.answers for t in a] == [t.answers for t in b]
    n = len(a) // 2
    for orig, pert in zip(a[:n], a[n:]):
        assert pert.id == orig.id + "-perturbed"
        assert pert.answers != pytest.approx(orig.answers, rel=0.02)


def test_prompt_contains_no_numbers():
    assert not any(ch.isdigit() for ch in vision_tasks.PROMPT.replace("(1)", "").replace("(2)", ""))


def test_render_writes_png(tmp_path):
    p = vision_tasks.render(vision_tasks.build()[0], tmp_path)
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ---------- grader ----------
def test_perfect_answers_score_100():
    ans = {t.id: t.answer for t in text_tasks.TASKS}
    ans.update({t.id: list(t.answers) for t in vision_tasks.build()})
    s = grade.summary(grade.grade(ans))
    assert s["overall"] == 1.0 and s["perturbation_gap"] == 0.0


def test_model_that_ignores_image_shows_gap():
    # a "model" that always answers the original image, even for the perturbed one
    tasks = vision_tasks.build()
    n = len(tasks) // 2
    ans = {t.id: list(t.answers) for t in tasks[:n]}
    ans.update({p.id: list(o.answers) for o, p in zip(tasks[:n], tasks[n:])})
    s = grade.summary(grade.grade(ans))
    assert s["vision_original"] == 1.0
    assert s["vision_perturbed"] == 0.0
    assert s["perturbation_gap"] == 1.0


def test_export_has_no_answers(tmp_path):
    out = tmp_path / "p.jsonl"
    n = grade.export_prompts(str(out))
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == n and all("answer" not in r and "answers" not in r for r in rows)
