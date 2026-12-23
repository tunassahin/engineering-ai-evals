# Methodology

How the tasks in this repository are written, reviewed and graded. The process mirrors how
engineering evaluation data is built for AI training: one person writes a task, another
reviews it adversarially, and nothing ships until the answer is verifiable.

## 1. Writing a task

A good engineering eval task is one that a competent engineer solves reliably and a model
gets wrong for a *real* reason (a modelling mistake, a units slip, misreading a figure),
not because the prompt is ambiguous.

Checklist the writer works through:

- Self-contained. Every value needed is given, with units. No "look up the material" unless the lookup is the skill being tested.
- One unambiguous answer. A single number (or a fixed tuple) with stated units. If two textbook methods give different answers, the prompt names the method.
- Ground truth in code. The reference answer is computed from first principles in this repo, never typed by hand, so a reviewer can check every step.
- Tolerance measured, not guessed. [go-no-go](https://tunasahin.com/projects/go-no-go/) works out how far right answers spread and how close the nearest wrong method comes; the tolerance goes in between. Text tasks have 1 %, the pressure vessel 2 % because the ASME formula is 1.5 % away from the textbook one. Figure tasks have 2 %, because rounding the reactions can move the moment by up to 1.8 %.
- Rubric for the reasoning. 3+ criteria that separate a correct method from a lucky number (e.g. "uses the tensile stress area, not the nominal area").
- No answer leakage. The prompt never contains the result or an intermediate that gives it away (enforced by a test).

## 2. Reviewing a task

The reviewer's job is to break the task before a model does:

| Check | What the reviewer asks |
|---|---|
| Correctness | Re-derive the answer independently. Does it match the code to the tolerance? |
| Ambiguity | Could a careful engineer read the prompt another way and get a different number? |
| Units & conventions | Gauge vs absolute pressure, radius vs diameter, weak vs strong axis: all stated? |
| Difficulty | Is it trivially solvable by keyword matching? Does it test reasoning or recall? |
| Grading robustness | Would a correct answer with sensible rounding pass? Would a classic wrong method fail? (Run go-no-go; if there is no room between the two, change the numbers.) |

Typical review outcomes: *approve*, *approve with edits* (fix wording, tighten units) or
*reject* (not verifiable, multiple valid answers, or answer leaked).

## 3. Multimodal tasks and perturbations

Figure-based tasks test whether a model actually reads the image. All values live only
in the drawing; the text prompt is identical for every image.

Each original image has a perturbed twin: one load is changed in magnitude and position,
and the generator rejects any perturbation that moves either answer by less than 10 %.
This makes a specific failure measurable:

- a model that reads the figure scores the same on originals and twins;
- a model that anchors on a memorised or "typical" answer, or on the original it saw first,
  scores well on originals and badly on twins.

The grader reports this as the perturbation gap = accuracy(original) − accuracy(perturbed).

## 4. Grading

`python -m evals.grade answers.json` compares each answer against the computed ground truth
within tolerance and prints per-task PASS/FAIL plus a summary (text accuracy, vision accuracy
on originals and twins, perturbation gap). Rubrics are provided for human or model-judge
grading of the reasoning trace.

In SketchBench an accepted answer that is more than 0.5 % off is too far away for rounding, so
it doesn't count until a person has read the reply and written the verdict and the reason into
`review.json`. No other score can be changed by hand.
