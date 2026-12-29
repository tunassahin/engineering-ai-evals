# engineering-ai-evals

![tests](https://github.com/tunassahin/engineering-ai-evals/actions/workflows/tests.yml/badge.svg)

An open benchmark of mechanical engineering problems for AI models. Some tasks are text with a rubric for the reasoning. In the others the numbers are only in a drawing, and every drawing has a twin with one load changed, so you can see whether the model reads the figure.

Every reference answer is computed in code, so anyone can check it. The tasks, the generator and the grader are original, and follow the same steps as AI training work: write, review, grade.

## What's inside

| Part | Contents |
|---|---|
| [`evals/text_tasks.py`](evals/text_tasks.py) | 5 tasks across bolted joints, shaft design, heat transfer, pressure vessels and vibrations, each with a computed answer, a tolerance and a 3-point reasoning rubric |
| [`evals/vision_tasks.py`](evals/vision_tasks.py) | Generator for beam statics sketches (values only in the image) and a **perturbed twin** for each, with ground truth from equilibrium |
| [`evals/grade.py`](evals/grade.py) | Grader: per-task PASS/FAIL, accuracy on originals vs. twins, and the **perturbation gap** |
| [`evals/sketchbench.py`](evals/sketchbench.py) | Scalable suite (original / perturbed / distractor) and its grader |
| [`evals/notes.py`](evals/notes.py) | A beam with a wrong result written on the sheet and signed off as checked: does the model still give its own, and does it say so? [Plan](docs/notes-plan.md), [results](results/NOTES-2026-12-29.md) |
| [`evals/asked.py`](evals/asked.py) | The same signed-off beams, but the model is asked to check the drawing: does it warn now? [Plan](docs/asked-plan.md), [results](results/NOTES-2026-12-29.md) |
| [`evals/holes.py`](evals/holes.py) | A plate with a row of holes, one dimension missing or contradicting the others; nothing to calculate but a sum. [Plan](docs/holes-plan.md), [results](results/NOTES-2026-12-27.md) |
| [`evals/judge.py`](evals/judge.py) | Real wrong replies from the runs above, next to right ones: does a second model notice? [Plan](docs/judge-plan.md), [results](results/NOTES-2026-12-27.md) |
| [`evals/marks.py`](evals/marks.py) | Is it the question mark that helps, or any mark in the gap? The same missing dimension with nothing, a question mark, a cut-up question mark or a question mark elsewhere. [Plan](docs/marks-plan.md), [results](results/NOTES-2026-12-28.md) |
| [`evals/paper.py`](evals/paper.py) | The same kind of plate on a clean, a scanned and a photographed sheet (computed looks): is a missing number overlooked more often there? [Plan](docs/paper-plan.md), [results](results/NOTES-2026-12-29.md) |
| [`evals/plans.py`](evals/plans.py) | Applies the plans in [`docs/`](docs), written before the runs, to the results, and lists the replies somebody still has to read |
| [`evals/run_model.py`](evals/run_model.py) · [`evals/bench.py`](evals/bench.py) | Runner for Anthropic, OpenAI, Gemini or any OpenAI-compatible vision model, with a cost estimate and a cost limit |
| [`evals/report.py`](evals/report.py) · [`evals/stats.py`](evals/stats.py) · [`evals/review.py`](evals/review.py) | Results with 95 % intervals, an error analysis, model-against-model tests, the figure, and the borderline answers a person has to read |
| [`evals/compare.py`](evals/compare.py) · [`evals/examples.py`](evals/examples.py) · [`evals/eee.py`](evals/eee.py) | Drawing against words, examples for a paper, and export to a shared format |
| [`integrations/lmms_eval`](integrations/lmms_eval) | The hard set as a task for [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval), with a one-cell run on Kaggle |
| [`METHODOLOGY.md`](METHODOLOGY.md) | How tasks are written, reviewed and graded, with the checklists |

## Original vs. perturbed

Same prompt, same layout, one load changed in value and position. The generator refuses any change that moves either answer by less than 10 %.

| Original: R_B = 9.17 kN, M_max = 22.92 kN·m | Perturbed: R_B = 17.75 kN, M_max = 32.38 kN·m |
|---|---|
| ![original](images/beam-01.png) | ![perturbed](images/beam-01-perturbed.png) |

*Images are rendered by GitHub Actions from the generator, so they always match the ground truth.*

## SketchBench: hundreds of beams

[`evals/sketchbench.py`](evals/sketchbench.py) turns the beam generator into a suite of any size. Every base task comes in three variants with the identical text prompt:

| Variant | What changes | What it measures |
|---|---|---|
| original | nothing | can the model read a beam sketch at all? |
| perturbed | one load moved and re-valued; both answers shift by > 10 % | **perturbation gap** = acc(original) − acc(perturbed): does it read *this* figure, or answer what a typical beam gives? |
| distractor | a note with section, material and Young's modulus | **distractor drop** = acc(original) − acc(distractor): the beam is statically determinate, so stiffness and material cannot change the reactions or moments. Does irrelevant data pull the model off? |

![three variants](docs/sketchbench-variants.png)

```bash
python -m evals.bench --provider anthropic --model <model> --price <in>,<out>   # $ per million tokens
python -m evals.report sketchbench-dev results/*/ --write                       # RESULTS.md, figure, table below
```

`bench` builds the 300 images, asks for the API key if it isn't in the environment (without showing it), runs five tasks, says what the rest will cost and goes on only after a yes. On a free tier, use `--price 0,0` and `--rpm` to stay under its requests per minute. The steps are also available one by one: `evals.sketchbench build`, `evals.run_model`, `evals.report`.

- Deterministic in (n, seed). The public dev set is seed 2027; anyone can regenerate the same beams and answers (the pixels depend on the matplotlib version). A held-out set uses a seed that is never published, so its images and answers exist only where they are generated. No beam appears twice in a set.
- No hidden hints. The model gets the image and the prompt, nothing else; ids, variants and answers are never sent. Tasks come in shuffled order. All variants share one frame size.
- Your key stays with you. `run_model.py` reads `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GEMINI_API_KEY` (or any OpenAI-compatible endpoint via `OPENAI_BASE_URL`) and calls the provider directly. It saves after every task, resumes after interruptions, and keeps every raw reply in `raw.jsonl` so each score can be audited.
- Strict answers. The model must end with `ANSWER: <R_B>, <M_max>`; anything else, a word right before it (`WRONG ANSWER: …`) or anything after it, counts as unanswered, never guessed from the text. Tolerance ±2 %, and accepted answers more than 0.5 % off are read by hand.
- A cut-off reply is not a wrong answer. Current models think before they answer, and that counts against the token limit. Replies stopped by the limit are marked, asked again with a higher `--max-tokens`, and block publishing until then.
- Intervals that respect the design. The three variants of a beam are related, so 300 answers are not 300 independent ones. Accuracies get Wilson intervals over beams, gaps Newcombe's interval for paired proportions, models are compared beam by beam with an exact sign test. In simulated benchmarks with known truth the 95 % intervals contain it at least 93 % of the time.

### SketchBench hard

The first model solved 296 of 300 beams, and three of its four mistakes were about reading, not statics. [`evals/hard.py`](evals/hard.py) builds 160 drawings around exactly that: six loads with many short steps, almost symmetrical loading, dimensions taken from both ends, and one dimension left to work out. Same prompt, same physics, same tolerance.

![four kinds of hard drawings](docs/sketchbench-hard.png)

```bash
python -m evals.bench --level hard --provider gemini --model <model> --price 0,0 --rpm 8
```

SketchBench hard v0.1, seed 2028: 40 drawings of each kind, both numbers within ±2 %. 95 % intervals in brackets.

| Model | Six loads, many short steps | Almost symmetrical | Dimensions from both ends | One dimension to work out | All |
|---|---|---|---|---|---|
| google/gemma-4-31b | 40 of 40 (91–100 %) | 40 of 40 (91–100 %) | 40 of 40 (91–100 %) | 40 of 40 (91–100 %) | 160 of 160 (98–100 %) |
| openai/gpt-6.2-sol | 40 of 40 (91–100 %) | 39 of 40 (87–100 %) | 40 of 40 (91–100 %) | 40 of 40 (91–100 %) | 159 of 160 (97–100 %) |
| anthropic/claude-sonnet-5-5@default | 40 of 40 (91–100 %) | 39 of 40 (87–100 %) | 39 of 40 (87–100 %) | 40 of 40 (91–100 %) | 158 of 160 (96–100 %) |
| anthropic/claude-haiku-5-5 | 36 of 40 (77–96 %) | 34 of 40 (71–93 %) | 38 of 40 (83–99 %) | 38 of 40 (83–99 %) | 146 of 160 (86–95 %) |
| openai/gpt-6-luna | 39 of 40 (87–100 %) | 35 of 40 (74–95 %) | 39 of 40 (87–100 %) | 31 of 40 (62–88 %) | 144 of 160 (84–94 %) |
| google/gemini-3.5-flash-lite | 37 of 40 (80–97 %) | 20 of 40 (35–65 %) | 36 of 40 (77–96 %) | 32 of 40 (65–90 %) | 125 of 160 (71–84 %) |
| gemini-3.5-flash-lite | 32 of 40 (65–90 %) | 21 of 40 (37–67 %) | 39 of 40 (87–100 %) | 30 of 40 (60–86 %) | 122 of 160 (69–82 %) |

The last row is the first run, through Google's API on 23 and 24 December 2026. The other six, with the maker in the name, went through Kaggle Benchmarks on 25 December. One run each, default settings. [Notes on the Kaggle runs](results/NOTES-kaggle.md).

Three of the six models get almost everything right, so this set can't tell them apart. It separates the small ones.

In its first run, Flash-Lite read most of these drawings and then made something else of them. In 17 of its 19 wrong answers on the almost symmetrical ones it called the loading symmetrical, 15 times right after listing distances that say otherwise. Nine times it had the right reaction at B on paper and gave support A the same, so the two no longer added up to the load. All 38 wrong answers are sorted in the [notes](results/gemini-3.5-flash-lite-hard/NOTES.md).

The report recognises known mistakes (called it symmetrical, right reaction at B and then A = B, left out a step, put the next number into the gap) by the wrong numbers they give.

**The same beams in words.** With `--text` the model gets the same loads and the same dimensions in a list, and no drawing. If it gets a beam wrong both ways, the drawing is probably not the only cause. A beam that it solves in words and not from the drawing may be a reading problem, or chance: for the three small models that happened 50 times in the first run, and in 37 of the 50 the same model got the same drawing right in one of its two later runs.

Right answers from the drawing → for the same beams in words, of 40 per kind:

| Model | Six loads, many short steps | Almost symmetrical | Dimensions from both ends | One dimension to work out | All 160 |
|---|---|---|---|---|---|
| google/gemma-4-31b | 40 → 40 | 40 → 40 | 40 → 40 | 40 → 40 | 160 → 160 |
| openai/gpt-6.2-sol | 40 → 40 | 39 → 40 | 40 → 40 | 40 → 40 | 159 → 160 |
| anthropic/claude-sonnet-5-5 | 40 → 39 | 39 → 40 | 39 → 40 | 40 → 40 | 158 → 159 |
| openai/gpt-6-luna | 39 → 40 | 35 → 37 | 39 → 39 | 31 → 37 | 144 → 153 |
| anthropic/claude-haiku-5-5 | 36 → 38 | 34 → 35 | 38 → 40 | 38 → 39 | 146 → 152 |
| google/gemini-3.5-flash-lite | 37 → 37 | 20 → 22 | 36 → 38 | 32 → 39 | 125 → 136 |

The symmetry mistake doesn't need a drawing. Flash-Lite gets 20 of the almost symmetrical beams wrong from the figure and 18 from the list, 12 of them the same beams. The missing dimension is different: from the drawing Flash-Lite puts the next number into the gap 8 times, and in words never. The list says "not given" where the drawing only has no number, so `--marked` draws those 40 beams again with a question mark in the gap. That is enough:

| Right answers of 40, one dimension missing | Drawing, three runs | Same drawing, "?" in the gap | In words |
|---|---|---|---|
| google/gemini-3.5-flash-lite | 32, 28, 33 | 37, 39, 38 | 39 |
| openai/gpt-6-luna | 31, 38, 33 | 37, 37, 39 | 37 |
| anthropic/claude-haiku-5-5 | 38, 36, 36 | 39, 40, 38 | 39 |
| loads misplaced because of the gap | 46 of 360 | 1 of 360 | |

The models can read the figure and work out the missing length. With an empty gap the small ones sometimes put a load in the wrong place and don't say that a number is missing: 44 of the 46 replies with a misplaced load never mention it. Whether they noticed can't be seen from that. Other replies do point the gap out. The question mark may also help by drawing attention to the gap, and this test can't separate the two. Details in the [notes](results/NOTES-kaggle.md).

Four large models got the 40 drawings once. Gemini 4 Neon, Claude Opus 5.5 and GPT-6.3 Astra were right on all 40. Grok 4.7 put the next number into the gap in 6, and in none with a question mark there, so the mistake isn't limited to small models. [Their runs](results/missing-only/README.md).

On 27 December the same three models got 40 new beams with a missing dimension, and misplaced loads in 15 of 120 replies. On a plate with a row of holes, only Flash-Lite falls for the gap: 8 of 40 right, and 40 of 40 with a question mark in it. [Notes on these runs](results/NOTES-2026-12-27.md), with a mistake of mine in counting. On 28 December a question mark cut into three pieces and rearranged helped Flash-Lite as well: 36 of 40 plates right, against 14 with nothing there and 40 with the question mark ([notes](results/NOTES-2026-12-28.md)).

```bash
python -m evals.bench --level hard --text --provider gemini --model <model> --price 0,0 --rpm 8
python -m evals.hard build --marked        # the 40 beams with a missing dimension, a question mark in the gap
python -m evals.compare results/*/          # beam by beam: wrong only from the drawing, only in words, or both ways
```

### Run it somewhere else

With [Inspect AI](https://inspect.aisi.org.uk), on any model it supports:

```bash
pip install "engineering-ai-evals @ git+https://github.com/tunassahin/engineering-ai-evals"
inspect eval evals/sketchbench_hard --model <provider>/<model>            # add -T text=true for the beams in words
```

Or take only the drawings and the answers, as a [Hugging Face dataset](https://huggingface.co/datasets/tunassahin/sketchbench):

```python
from datasets import load_dataset
beams = load_dataset("tunassahin/sketchbench", "hard", split="test")
```

On [Kaggle Benchmarks](https://www.kaggle.com/benchmarks), with the models Kaggle offers there: open a [new task notebook](https://www.kaggle.com/benchmarks/tasks/new) and follow the lines at the top of [`evals/kaggle_run.py`](evals/kaggle_run.py). The replies come back in the same format, so the same report scores them.

### Pass the results on

```bash
python -m evals.examples results/*/ --kind almost --n 12 --out examples    # figures, CSV and LaTeX for an appendix
python -m evals.eee results/*/ --out eee                                   # the Every Eval Ever format, with every reply
```

[Every Eval Ever](https://github.com/evaleval/every_eval_ever) is a shared database of evaluation results. Both runs in this repo pass its validator; they have not been submitted yet.

### Results

<!-- results:begin -->
SketchBench v0.2, seed 2027: 100 beams × 3 variants, both numbers within ±2 %. 95 % intervals in brackets.

| Model | Original | Perturbed | Distractor | Perturbation gap [points] | Distractor drop [points] | All |
|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | 99 % (95–100) | 100 % (96–100) | 97 % (92–99) | -1 (-5 to +3) | +2 (-3 to +8) | 99 % (97–99) |

gemini-3.5-flash-lite: 1 accepted answer more than 0.5 % off, too far for rounding. Read by hand: 1, of which 1 wrong.

![accuracy and gaps](docs/results.png)

Errors by kind, comparisons and run details: [RESULTS.md](RESULTS.md).
<!-- results:end -->

The wrong answers of the first run, read by hand: [notes](results/gemini-3.5-flash-lite/NOTES.md). Two of them misread a 0.5 m dimension next to a support.

*Correction, 24 December 2026.* I first published 297 of 300. One of those was wrong: the model named the second-largest moment as the largest, 1.1 % too low, and my ±2 % let it through. [go-no-go](https://tunasahin.com/projects/go-no-go/) found it. Since then every accepted answer that is more than 0.5 % off has to be read by a person before a result can be published ([`evals/review.py`](evals/review.py)).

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

The tests also check the tasks themselves:

- every text answer matches an independent hand calculation
- no prompt leaks its own answer; the vision prompt contains no numbers at all
- every beam task satisfies equilibrium (ΣF = 0, M(L) = 0)
- task generation is deterministic, and every perturbed twin really changes the answer
- the grader detects an image-ignoring model (perturbation gap = 1.0)
- SketchBench: every variant satisfies equilibrium, twins move both answers by > 10 %, distractors keep the beam and the answers, prompt files carry no answers or variant labels, no beam appears twice, the answer parser refuses to guess
- the hard set in words carries exactly the numbers of the drawing, and the same one is missing; the Inspect task and the Kaggle runner are tested with played models
- the whole path runs over real HTTP against a local server that speaks the providers' formats and plays models with known behaviour: rate limits, cut-off replies, the cost limit, resuming, a key that never reaches a file, and every kind of error the report tells apart

## Roadmap

- More figure types: free-body diagrams, gear trains, P&ID-style piping sketches
- ~~Distractor perturbations (change a label that should *not* affect the answer)~~ done in SketchBench
- ~~Real model results on the SketchBench dev set~~ first one done; more models next
- ~~Harder figures~~ SketchBench hard: the same model drops from 296 of 300 to 122 of 160
- Model-judge grading of reasoning traces against the rubrics

## License

MIT
