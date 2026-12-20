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
| [`evals/sketchbench.py`](evals/sketchbench.py) · [`evals/run_model.py`](evals/run_model.py) | Scalable suite (original / perturbed / distractor), grader and report, and a runner for Anthropic or OpenAI-compatible vision models |
| [`METHODOLOGY.md`](METHODOLOGY.md) | How tasks are written, reviewed and graded — the checklists behind every task |

## Original vs. perturbed

Same prompt, same layout — one load changed in value and position. The generator refuses any perturbation that moves either answer by less than 10 %.

| Original — R_B = 9.17 kN, M_max = 22.92 kN·m | Perturbed — R_B = 17.75 kN, M_max = 32.38 kN·m |
|---|---|
| ![original](images/beam-01.png) | ![perturbed](images/beam-01-perturbed.png) |

*Images are rendered by GitHub Actions from the generator, so they always match the ground truth.*

## SketchBench: the same idea at scale

[`evals/sketchbench.py`](evals/sketchbench.py) turns the beam generator into a suite of any size. Every base task comes in **three variants** with the identical text prompt:

| Variant | What changes | What it measures |
|---|---|---|
| original | — | can the model read a beam sketch at all? |
| perturbed | one load moved and re-valued; both answers shift by > 10 % | **perturbation gap** = acc(original) − acc(perturbed): does it read *this* figure, or answer what a typical beam gives? |
| distractor | a note with section, material and Young's modulus | **distractor drop** = acc(original) − acc(distractor): the beam is statically determinate, so stiffness and material cannot change the reactions or moments. Does irrelevant data pull the model off? |

![three variants](docs/sketchbench-variants.png)

```bash
python -m evals.sketchbench build --n 100 --seed 2027 --out sketchbench-dev   # 300 images, ~10 s
python -m evals.run_model sketchbench-dev --provider anthropic --model <model> --limit 3
python -m evals.run_model sketchbench-dev --provider anthropic --model <model>
python -m evals.sketchbench report sketchbench-dev/key.json results/*/answers.json
```

- **Deterministic in (n, seed).** The public dev set is seed 2027; anyone can regenerate it bit for bit. A held-out set uses a seed that is never published, so its images and answers exist only where they are generated: fresh test sets on demand, no contamination.
- **No hidden hints.** `prompts.jsonl` holds only id, image and prompt, in shuffled order; variant labels and answers live in `key.json`. All variants share one frame size.
- **Your key stays with you.** `run_model.py` reads `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` (or any OpenAI-compatible endpoint via `OPENAI_BASE_URL`) and calls the provider directly. It saves after every task, resumes after interruptions, and keeps every raw reply in `raw.jsonl` so each score can be audited.
- **Strict answers.** The model must end with `ANSWER: <R_B>, <M_max>`; anything else counts as unanswered, never guessed from the text. Tolerance ±2 %.

### Results

None yet. Only real runs, with their `answers.json` and `meta.json`, will be listed here.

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
- SketchBench: every variant satisfies equilibrium, twins move both answers by > 10 %, distractors keep the beam and the answers, prompt files carry no answers or variant labels, the answer parser refuses to guess, the runner resumes and keeps raw replies

## Roadmap

- More figure types: free-body diagrams, gear trains, P&ID-style piping sketches
- ~~Distractor perturbations (change a label that should *not* affect the answer)~~ done in SketchBench
- Real model results on the SketchBench dev set
- Model-judge grading of reasoning traces against the rubrics

## License

MIT
