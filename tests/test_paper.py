"""Drawing against words, the examples for an appendix, and the shared result format."""

import csv
import json
import re
import shutil
import subprocess
import sys

import pytest

from evals import __version__, compare, eee, examples, hard, run_model

N, SEED = 3, 11
TASKS = {t.id: t for t in hard.build_hard(N, SEED)}


def play(folder, model, text, answer, said="Working."):
    """A finished run of a model that answers with answer(task)."""
    suite = hard.write_suite(N, SEED, folder / f"suite{text}", text, images=False)
    if not text:
        (suite / "images").mkdir(exist_ok=True)
        for i in TASKS:
            (suite / "images" / f"{i}.png").write_bytes(i.encode())
    by_words = {f"{hard.TEXT_PROMPT}\n\n{hard.describe(t)}": t for t in TASKS.values()}

    def ask(prompt, png):
        t = TASKS[png.decode()] if png else by_words[prompt.removesuffix(run_model.FORMAT)]
        a = answer(t)
        return run_model.Reply(f"{said}\nANSWER: {a[0]:.3f}, {a[1]:.3f}", model=model, tokens_in=10, tokens_out=5)
    out = folder / "results" / f"{model.replace('/', '_')}-hard{'-text' if text else ''}"
    run_model.run(suite, out, ask, meta={"provider": "played", "model": model})
    return out


def right(t): return t.answers


def trap(t):
    return hard.misreadings(t)["called it symmetrical"][0] if t.variant == "almost" else t.answers


SAID = ("1. **Symmetry:**\n- Is the loading symmetrical? \n"
        r"- Because the loading is symmetric, $R_A = R_B = 22\text{ kN}$ and the reactions are equal, 100% & done.")


@pytest.fixture
def results(tmp_path):
    play(tmp_path, "lab/reader", False, trap, SAID)          # a reading problem: fine in words
    play(tmp_path, "lab/reader", True, right)
    play(tmp_path, "lab/habit", False, trap, SAID)           # wrong both ways
    play(tmp_path, "lab/habit", True, trap, SAID)
    play(tmp_path, "lab/alone", False, right)
    return tmp_path / "results"


def test_a_run_knows_its_suite_without_the_folder(results):
    r = hard.HardRun(results / "lab_reader-hard")
    assert r.complete and not r.text and sum(r.right.values()) == 3 * N
    meta = results / "lab_reader-hard" / "meta.json"
    meta.write_text(meta.read_text().replace(json.loads(meta.read_text())["suite_sha256"], "0" * 16))
    with pytest.raises(ValueError, match="another suite"):
        hard.HardRun(results / "lab_reader-hard")


def test_drawing_against_words(results, capsys):
    compare.main([str(f) for f in results.iterdir()])
    out = capsys.readouterr().out
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in out.splitlines() if line.startswith("| lab/")]
    assert [r for r in rows if r[0] == "lab/reader"] == [
        ["lab/reader", "3 → 3 of 3", "0 → 3 of 3", "3 → 3 of 3", "3 → 3 of 3", "9 → 12 of 12", rows[1][6]],
        ["lab/reader", "3", "0", "0", "0.25", "3, 0", "3, 0"]]
    assert [r for r in rows if r[0] == "lab/habit"][1] == ["lab/habit", "0", "0", "3", "1", "3, 3", "3, 3"]
    assert "lab/alone: only from the drawing" in out
    assert rows[1][6].startswith("+25 (")


def test_different_beams_are_not_paired(results, tmp_path):
    shutil.rmtree(results / "lab_reader-hard-text")
    meta = results / "lab_habit-hard-text" / "meta.json"
    m = json.loads(meta.read_text())
    m["provider"] = "somebody else"
    meta.write_text(json.dumps(m))
    assert compare.pairs(compare.load(results.iterdir())) == []


def test_examples(results, tmp_path):
    out = tmp_path / "ex"
    examples.main([*(str(f) for f in results.iterdir()), "--n", "4", "--out", str(out)])
    rows = list(csv.DictReader(open(out / "examples.csv", encoding="utf-8")))
    assert [r["model"] for r in rows] == ["lab/habit", "lab/reader"] * 2        # in turn
    assert len({r["task"] for r in rows[:3]}) == 3                              # three beams before any comes again
    assert {(r["model"], r["same_beam_in_words"]) for r in rows} == {("lab/habit", "wrong"), ("lab/reader", "right")}
    for r in rows:
        t = TASKS[r["task"]]
        assert float(r["right_R_B_kN"]) == pytest.approx(t.answers[0], abs=1e-3) and r["slip"] == "called it symmetrical"
        assert r["model_said"] == "Because the loading is symmetric, R_A = R_B = 22 kN and the reactions are equal, 100% & done."
        assert (out / "figures" / f"{r['task']}.pdf").exists() and (out / "figures" / f"{r['task']}.png").exists()
    # the reviewers must not learn who made it
    everything = b"".join(p.read_bytes() for p in out.rglob("*") if p.is_file())
    assert not re.search(rb"tuna|sahin|engineering-ai-evals", everything, re.I)
    if shutil.which("pdflatex"):
        (out / "t.tex").write_text(r"\documentclass{article}\usepackage{graphicx}\begin{document}\input{examples}\end{document}")
        p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "t.tex"], cwd=out, capture_output=True)
        assert p.returncode == 0, p.stdout[-800:]


@pytest.mark.parametrize("line, clean", [
    (r"   - At $x = 3.0\text{ m}$ (under $16\text{ kN}$): $M = 2 \times 3$", "At x = 3.0 m (under 16 kN): M = 2 × 3"),
    (r"**Total:** $\frac{126.5}{8} = 15.8\,\text{kN}\cdot\text{m}$", "Total: (126.5)/(8) = 15.8 kN·m"),
    ("2 * 3 = 6", "2 * 3 = 6")])
def test_a_quote_loses_markup_only(line, clean):
    assert examples.plain(line) == clean


def test_nothing_to_show(results, tmp_path):
    with pytest.raises(SystemExit, match="No wrong answers"):
        examples.main([str(results / "lab_alone-hard"), "--out", str(tmp_path / "ex")])


@pytest.mark.parametrize("run", ["results/gemini-3.5-flash-lite", "results/gemini-3.5-flash-lite-hard"])
def test_every_eval_ever(run, tmp_path):
    path = eee.convert(run, tmp_path)
    assert path == eee.convert(run, tmp_path)
    log = json.loads(path.read_text())
    rows = [json.loads(x) for x in (tmp_path / log["detailed_evaluation_results"]["file_path"]).read_text().splitlines()]
    share = {r["evaluation_result_id"]: r["score_details"] for r in log["evaluation_results"]}
    whole, *kinds = share.values()
    assert whole["score"] == pytest.approx({300: 296 / 300, 160: 122 / 160}[len(rows)])
    for k, d in list(share.items())[1:]:
        mine = [r["evaluation"]["score"] for r in rows if r["evaluation_result_id"] == k]
        assert len(mine) == d["uncertainty"]["num_samples"] and sum(mine) / len(mine) == pytest.approx(d["score"])
    if shutil.which("every_eval_ever") or shutil.which("every_eval_ever", path=sys.prefix + "/bin"):
        tool = shutil.which("every_eval_ever") or shutil.which("every_eval_ever", path=sys.prefix + "/bin")
        p = subprocess.run([tool, "validate", "data/*/*/*/*.json*"], cwd=tmp_path, capture_output=True, text=True)
        assert p.returncode == 0, p.stdout[-2000:]


def test_unfinished_or_unread_runs_are_not_converted(results, tmp_path):
    raw = results / "lab_reader-hard" / "raw.jsonl"
    lines = raw.read_text().splitlines(True)
    raw.write_text("".join(lines[:-1]))
    with pytest.raises(SystemExit, match="not finished"):
        eee.convert(results / "lab_reader-hard", tmp_path)
    row = json.loads(lines[-1])
    a = TASKS[row["id"]].answers
    row["reply"] = f"ANSWER: {a[0] * 1.01}, {a[1]}"         # the reply counts, not what was read from it earlier
    raw.write_text("".join(lines[:-1]) + json.dumps(row) + "\n")
    with pytest.raises(SystemExit, match="read these answers first"):
        eee.convert(results / "lab_reader-hard", tmp_path)
    with pytest.raises(SystemExit, match="Who made"):
        eee.model_id("somemodel-1")


def test_one_version():
    assert f'version = "{__version__}"' in open("pyproject.toml").read()
