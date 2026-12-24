"""SketchBench hard as a task for Inspect AI (https://inspect.aisi.org.uk).

    pip install "engineering-ai-evals @ git+https://github.com/tunassahin/engineering-ai-evals"
    inspect eval evals/sketchbench_hard --model google/gemini-3.5-flash-lite
    inspect eval evals/sketchbench_hard -T text=true --model ...      # the same beams in words

(In a clone of the repository the task is the file: `inspect eval evals/inspect_task.py`.)

Nothing is downloaded: the beams, the drawings and the answers are made from a
seed. The prompt, the answer line and the tolerance are those of `evals.bench`.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ContentImage, ContentText
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, grouped, scorer, stderr
from inspect_ai.solver import TaskState, generate

from evals import hard
from evals.review import borderline
from evals.run_model import FORMAT, parse_answer
from evals.sketchbench import _ok


@scorer(metrics=[accuracy(), stderr(), grouped(accuracy(), "kind", all=False)])
def both_numbers():
    """Right if both numbers are within ±2 %. `borderline`: accepted, but too far off for rounding, so read it."""
    async def score(state: TaskState, target: Target) -> Score:
        want, got = json.loads(target.text), parse_answer(state.output.completion)
        right = got is not None and _ok(got, want)
        return Score(value=CORRECT if right else INCORRECT, answer=None if got is None else f"{got[0]:g}, {got[1]:g}",
                     explanation="no ANSWER line" if got is None else f"expected {want[0]:.4g} kN and {want[1]:.4g} kN*m",
                     metadata={"borderline": right and borderline(got, want)})
    return score


@task
def sketchbench_hard(n: int = 40, seed: int = 2028, text: bool = False) -> Task:
    """n beams of each of the four kinds, drawn, or with text=true in words."""
    folder = Path(tempfile.mkdtemp(prefix="sketchbench-"))
    hard.write_suite(n, seed, folder, text)
    key = json.loads((folder / "key.json").read_text())["key"]
    samples = []
    for line in (folder / "prompts.jsonl").read_text().splitlines():
        t = json.loads(line)
        content = [ContentText(text=t["prompt"] + FORMAT)]
        if not text:
            content.insert(0, ContentImage(image=str(folder / t["image"])))
        samples.append(Sample(id=t["id"], input=[ChatMessageUser(content=content)], target=json.dumps(key[t["id"]]["answers"]),
                              metadata={"kind": key[t["id"]]["variant"]}))
    return Task(dataset=MemoryDataset(samples, name=hard.SUITES[text]), solver=generate(), scorer=both_numbers(),
                version=hard.VERSION, metadata={"seed": seed, "n": n})
