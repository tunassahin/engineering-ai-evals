# engineering-ai-evals

![tests](https://github.com/tunassahin/engineering-ai-evals/actions/workflows/tests.yml/badge.svg)

An open, **verifiable** benchmark of mechanical engineering problems for evaluating AI models — text tasks with rubric-graded reasoning, plus **image-grounded tasks with controlled perturbations** that reveal whether a model actually reads the figure.

Every reference answer is computed from first principles in code, so each one can be audited and reproduced. The tasks, generator and grader are all original work, built to show the writing → review → grading workflow used for AI training data.

## What's inside

| Part | Contents |
|---|---|
| [`evals/text_tasks.py`](evals/text_tasks.py) | 5 tasks across bolted joints, shaft design, heat transfer, pressure vessels and vibrations — each with a computed answer, a tolerance and a 3-point reasoning rubric |
| [`evals/vision_tasks.py`](evals/vision_tasks.py) | Generator for beam statics sketches (values only in the image) and a **perturbed twin** for each, with ground truth from equilibrium |
| [`evals/grade.py`](evals/grade.py) | Grader: per-task PASS/FAIL, accuracy on originals vs. twins, and the **perturbation gap** |
| [`METHODOLOGY.md`](METHODOLOGY.md) | How tasks are written, reviewed and graded — the checklists behind every task |

## Original vs. perturbed

Same prompt, same layout — one load changed in value and position. The generator refuses any perturbation that moves either answer by less than 10 %.

| Original — R_B = 9.17 kN, M_max = 22.92 kN·m | Perturbed — R_B = 17.75 kN, M_max = 32.38 kN·m |
|---|---|
| ![original](images/beam-01.png) | ![perturbed](images/beam-01-perturbed.png) |

*Images are rendered by GitHub Actions from the generator, so they always match the ground truth.*

## Usage

```bash
pip install -r requirements.txt
python -m evals.vision_tasks                   # render images/ + manifest.json
python -m evals.grade --export prompts.jsonl   # prompts for the model (no answers)
python -m evals.grade answers.json             # score the model's answers
```

`answers.json` maps task id → number for text tasks, or `[R_B, M_max]` for beam tasks.

Example: a simulated model that reads every original correctly but answers each perturbed image as if it were the original:

```text
FAIL  perturbed beam-06-perturbed        expected [1.875, 13.125]  got [1.25, 7.5]
{
  "text": 1.0,
  "vision_original": 1.0,
  "vision_perturbed": 0.0,
  "perturbation_gap": 1.0,
  "overall": 0.647
}
```

## Quality checks (tests)

The test suite enforces the rules from the methodology, not just the code:

- every text answer matches an **independent hand calculation**
- no prompt leaks its own answer; the vision prompt contains no numbers at all
- every beam task satisfies **equilibrium** (ΣF = 0, M(L) = 0)
- task generation is deterministic, and every perturbed twin really changes the answer
- the grader detects an image-ignoring model (perturbation gap = 1.0)

## Roadmap

- More figure types: free-body diagrams, gear trains, P&ID-style piping sketches
- Distractor perturbations (change a label that should *not* affect the answer)
- Model-judge grading of reasoning traces against the rubrics

## License

MIT
