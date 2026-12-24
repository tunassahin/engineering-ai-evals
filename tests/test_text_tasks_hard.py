"""The hard set in words: the same numbers as in the drawing, no more and no fewer."""

import json
import re

import pytest

from evals import bench, hard, run_model

TASKS = hard.build_hard(12, 5)


def beam_from(words: str):
    """Read the description like a person would, and work out the missing dimension from the overall one."""
    p = [float(x) for x in re.findall(r"load \d is ([\d.]+) kN", words)]
    rows = re.findall(r"- (A|load \d) to (load \d|B): (not given|[\d.]+ m)", words)
    at, span, steps = {}, None, []
    for a, b, d in rows:
        d = None if d == "not given" else float(d[:-2])
        if (a, b) == ("A", "B"):
            span = d
        else:
            steps.append((a, b, d))
    if span is None:
        span = sum(d for *_, d in steps)
    chain = len(steps) == len(p) + 1 and all(steps[i][1] == steps[i + 1][0] for i in range(len(p)))
    if chain:
        gap, x = span - sum(d or 0 for *_, d in steps), 0.0
        for a, b, d in steps:
            x += gap if d is None else d
            at[b] = x
    else:
        for a, b, d in steps:
            at[b if a == "A" else a] = d if a == "A" else span - d
    return span, [(q, at[f"load {i}"]) for i, q in enumerate(p, 1)]


@pytest.mark.parametrize("t", TASKS, ids=lambda t: t.id)
def test_the_words_give_the_same_beam(t):
    span, loads = beam_from(hard.describe(t))
    assert span == pytest.approx(t.span)
    assert [p for p, _ in loads] == [ld.p for ld in t.loads]
    assert [x for _, x in loads] == pytest.approx([ld.x for ld in t.loads])


@pytest.mark.parametrize("t", [t for t in TASKS if t.variant == "missing"], ids=lambda t: t.id)
def test_the_gap_is_a_gap_in_words_too(t):
    words = hard.describe(t)
    assert words.count("not given") == 1 and f"A to B: {t.span:g} m" in words


def test_words_show_the_numbers_of_the_drawing():
    import matplotlib.pyplot as plt
    for t in TASKS:
        fig, texts = hard.draw(t)
        plt.close(fig)
        def numbers(s): return sorted(re.findall(r"\d+(?:\.\d+)?", s))
        drawn = numbers(" ".join(x.get_text() for x in texts))
        said = numbers(re.sub(r"load \d", "", hard.describe(t)))
        assert drawn == said, t.id


def test_a_run_without_figures(tmp_path):
    suite = hard.write_suite(2, 5, tmp_path / "s", text=True)
    assert not (suite / "images").exists()
    tasks = {t.id: t for t in hard.build_hard(2, 5)}
    by_prompt = {json.loads(x)["prompt"]: tasks[json.loads(x)["id"]] for x in (suite / "prompts.jsonl").read_text().splitlines()}
    seen = []

    def ask(prompt, png):
        seen.append(png)
        a = by_prompt[prompt.removesuffix(run_model.FORMAT)].answers
        return f"ANSWER: {a[0]:.3f}, {a[1]:.3f}"

    run_model.run(suite, tmp_path / "r", ask)
    r = hard.HardRun(tmp_path / "r", suite)
    assert seen == [None] * 8 and r.complete and all(r.right.values())
    assert "given in words" in hard.markdown([r])


def test_text_belongs_to_the_hard_level():
    with pytest.raises(SystemExit):
        bench.main(["--provider", "gemini", "--model", "m", "--price", "0,0", "--text"])
