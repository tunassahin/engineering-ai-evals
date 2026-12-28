# Plan for the marks set, written before the first run

Written on 27 December 2026. No model has seen these drawings. Anything changed later is listed at the end.

## Question

On the plates of [27 December](../results/NOTES-2026-12-27.md) Gemini 3.5 Flash-Lite was right on 8 of 40 when one dimension had no number, and on 40 of 40 when a question mark stood in the gap. Why does the question mark help? Because of what it means, because something stands in the gap at all, or because there is a question mark anywhere on the sheet?

## Set

`python -m evals.marks build --part plates` and `--part beams`, version 0.1, with the generators, prompts and grading of the earlier sets. The dimension is missing on every drawing.

| | Plates (seed 2034) | Beams (seed 2035) |
|---|---|---|
| nothing in the gap | 40 | 40 |
| “?” in the gap | 40 | 40 |
| a meaningless shape in the gap | 40 | 40 |
| “?” in an empty corner, nothing in the gap | 40 | |

280 drawings. On every one at least one load or hole comes after the gap; where the last step of a beam is missing, all loads can be placed without it, so those beams were left out. None of the plates and beams was used in an earlier set (tested).

![One plate in the four versions](marks.png)

The shape is the question mark itself, cut into three slices that are rearranged and turned. It has the same size, colour and place as the question mark and nearly the same ink: in the pictures that are sent, less than 2 % apart on plates and less than 4 % on beams (tested on all of them). Nobody can promise that a shape has no meaning at all: X stands for an unknown, a box asks to be filled in, a dot can be read as a hole, and those were avoided for that reason.

## Model

Gemini 3.5 Flash-Lite, once, on Kaggle with its default settings: 280 replies. The other five models were right on at least 39 of 40 plates without a mark, so there is nothing a mark could improve. All replies are published, whatever comes out.

## What is counted

A reply counts as good when the gap did not mislead it: on plates all five distances right within 0.5 mm; on beams the loads where they belong.

On beams the two numbers don't always prove where the loads were put, so every reply that isn't plainly right is read by hand, also when only the reaction or only the moment is wrong. `evals.marks read` puts these replies in random order under plain numbers, without the kind of drawing, and blacks out question marks and words like "symbol". A reply can still give its drawing away, for example by not mentioning a gap at all; that is not perfect blinding. There is no verdict before all of them are read.

1. **First: does the effect come back?** “?” against nothing on plates, exact sign test (McNemar) over the 40 pairs, p < 0.05. If not, nothing is said about its cause.
2. **Main comparison:** “?” against the shape on plates, the same test, p < 0.05.
3. Four more, together at 0.05 after Holm: shape against nothing and distant “?” against nothing on plates; “?” against nothing and shape against nothing on beams.
4. “No difference shown” is not “the same”. The two marks are called equally good only if the shape helps (3) and the 90 % interval of the difference lies within 10 points either way. That is a practical line, not a test with a 5 % guarantee: if the shape were really 10 points worse, it could still be crossed in about 8 % of cases.

`python -m evals.marks report` applies these rules and was written and tested on made-up replies before the run.

## What will be said

| Outcome | Sentence |
|---|---|
| The shape helps, and does as well within 10 points | It doesn't take a question mark: this rearranged shape does as well. |
| The shape helps, the rest is open | The rearranged shape helps as well; whether the question mark does more is open. |
| The question mark does better | The question mark helps more than a rearranged shape of the same size. |
| The distant question mark helps too | A question mark also improved the answers when it stood away from the gap. |
| A mark makes the answers worse | That is said as well. |

**Never:** that any mark would do (one shape was tried), or that the model understands the question mark. A shape can be harder to notice or be taken for a broken character, and this set cannot tell.

## What this can see

If the question mark gives 97 % and the shape 70 %, the main comparison finds it nine times out of ten; at 80 % only about every second time. “Equally good” needs almost identical results: 40 against 39 of 40 is already not enough. On beams the model is right more often without a mark, so an effect there is found only if it is misled on about ten or more of the 40. Leaving out the beams with the last step missing helps a little.

## Weak points

One model, one run, one shape, simple drawings. The effect is large in this model only.

## Expected before the run

The shape helps nearly as much as the question mark (65 to 95 % right), the distant question mark changes little.

## Changes

Before the first run, on the evening of 27 December, after ChatGPT had checked plan and code: ten beams with the last step missing were replaced, every beam reply that isn't plainly right is read without knowing its drawing, no verdict before that, the ink is called nearly the same, the sentences claim less, and the Kaggle run refuses a folder that still holds the small set of a trial.

Asked on 28 December 2026. See [results/NOTES-2026-12-28.md](../results/NOTES-2026-12-28.md).

After the run: the plan says "read by hand"; the reading was done by Claude, not by a person. And the shape turned out not to be free of meaning, see the notes.
