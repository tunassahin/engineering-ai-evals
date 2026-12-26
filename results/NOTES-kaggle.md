# Six models on the hard set through Kaggle Benchmarks, 25 December 2026

One run per model with the default settings, 160 drawings each, the same prompt and the same drawings for all
([`kaggle_run.py`](../evals/kaggle_run.py) at commit 9781872). Every reply is in the `raw.jsonl` of its folder.

| Model | Right | Grader alone | Almost symmetrical | of the wrong ones there, B = half the load |
|---|---:|---:|---:|---:|
| google/gemma-4-31b | 160 | 160 | 40 of 40 | – |
| openai/gpt-6.2-sol | 159 | 160 | 39 of 40 | 0 of 1 |
| anthropic/claude-sonnet-5-5 | 158 | 159 | 39 of 40 | 1 of 1 |
| anthropic/claude-haiku-5-5 | 146 | 148 | 34 of 40 | 3 of 6 |
| openai/gpt-6-luna | 144 | 145 | 35 of 40 | 5 of 5 |
| google/gemini-3.5-flash-lite | 125 | 126 | 20 of 40 | 5 of 20 |

## The six borderline answers

Six answers were within 2 % of the key but more than 0.5 % off. All six count as wrong, and the reason for each is in the
`review.json` of its folder. Four come from a load put in the wrong place, one takes the moment at the wrong load, and one
(gpt-6.2-sol, `almost-001`) works out 30.6667 kN and then writes 30.8333 in the final line. That last one is a judgement call:
with it, gpt-6.2-sol would have 160.

Claude compared these six replies with the drawings, and I went with its reading.

## Symmetry again

In 19 of its 20 wrong answers on the almost symmetrical drawings, Flash-Lite's reply speaks of symmetry. In its first run, through
Google's API, it was 18 of 19. Five times it gives B half the load. Ten times it has B right and then gives A the same value, so the two
no longer add up. gpt-6-luna gave exactly half the load to B in all five it got wrong. claude-haiku-5-5 did it three
times. In `almost-006` it lists the loads at 0.5, 1, 4.5 and 5.5 m on a 6 m beam and calls them "symmetric about midspan".

## The same beams in words

Same loads, same dimensions, as a list and without a drawing.

| Model | From the drawing | In words | Almost symmetrical | Missing dimension |
|---|---:|---:|---:|---:|
| google/gemma-4-31b | 160 | 160 | 40 → 40 | 40 → 40 |
| openai/gpt-6.2-sol | 159 | 160 | 39 → 40 | 40 → 40 |
| anthropic/claude-sonnet-5-5 | 158 | 159 | 39 → 40 | 40 → 40 |
| openai/gpt-6-luna | 144 | 153 | 35 → 37 | 31 → 37 |
| anthropic/claude-haiku-5-5 | 146 | 152 | 34 → 35 | 38 → 39 |
| google/gemini-3.5-flash-lite | 125 | 136 | 20 → 22 | 32 → 39 |

**Symmetry comes along without the drawing.** Flash-Lite gets 12 of the almost symmetrical beams wrong both ways, 8 only from the
drawing and 6 only in words (exact sign test, p = 0.79). In words it has B right and gives A the same nine times. claude-haiku-5-5 gives half
the load to each support three times from the drawing and five times in words, on eight different beams.

**The missing dimension mostly doesn't.** From the drawing, Flash-Lite put the next number into the gap in all 8 beams it got
wrong, and every load after it moved along. In words that never happens, and the one beam it gets wrong there is another one
(8 against 1, p = 0.04, not corrected for looking at four kinds and five models). In its first run, through Google's API,
it got 7 of the same 8 beams wrong. gpt-6-luna misplaces the loads in 6 of its 9 wrong ones, in four of them because the number
*before* the gap is used twice. The other three are slips in the moment.

Three answers in words were borderline. All three count as wrong, reasons in the `review.json` files: two slips in adding up,
and one largest moment taken at mid-span "due to the symmetry". Claude read these three too.

## A question mark in the gap

The list says "not given" for the missing dimension, and the drawing only leaves the space empty. So going from the drawing to words
changes two things at once. To separate them, three models got the same 40 drawings again with one difference: a question mark
where the number is missing (`python -m evals.hard build --marked`).

| Model | Drawing | With "?" | In words | Loads misplaced because of the gap: drawing, "?" |
|---|---:|---:|---:|---:|
| google/gemini-3.5-flash-lite | 32 | 37 | 39 | 8, 1 |
| openai/gpt-6-luna | 31 | 37 | 37 | 6, 0 |
| anthropic/claude-haiku-5-5 | 38 | 39 | 39 | 2, 0 |

With the question mark, all three subtract the known steps from the full length, and the loads end up in the right place. The one
exception is Flash-Lite on `missing-035`, which works the gap out as 0.25 m instead of 0.5 m. Every other wrong answer here is a slip in
the arithmetic or in the largest moment. All 8 beams where Flash-Lite had put the next number into the gap are now right.

So the figure can be read, and the missing length can be worked out. What goes wrong is noticing that it is missing: without
the mark, Flash-Lite's replies to those 8 beams go through the numbers one after the other and don't mention the empty space.

Two answers of gpt-6-luna were borderline (`missing-016`, `missing-024`). Both have the loads in the right place and lose 0.5 when
adding up, so both count as wrong. Claude read them.

## Twice more

The same evening the three small models ran the whole set two more times ([`repeats`](repeats)). Flash-Lite's third run with the
question mark followed on 26 December, because the daily quota was used up.

| Missing dimension, right of 40 | Drawing, runs 1, 2, 3 | With "?" | Loads misplaced because of the gap |
|---|---:|---:|---:|
| google/gemini-3.5-flash-lite | 32, 28, 33 | 37, 39, 38 | 25 of 120 → 1 of 120 |
| openai/gpt-6-luna | 31, 38, 33 | 37, 37, 39 | 11 of 120 → 0 of 120 |
| anthropic/claude-haiku-5-5 | 38, 36, 36 | 39, 40, 38 | 10 of 120 → 0 of 120 |

It holds: 46 of 360 without the mark, 1 of 360 with it. The last column is counted from the replies, by the positions they write down.
Flash-Lite fills the gap with the next number in 7 of the 8 beams again in the second run and in 4 in the third. Sometimes it takes the
number before the gap instead. On `missing-008` it sees the gap by itself and works it out as 4.5 m instead of 4.
In its last run with the mark it works out the gap in all 40. The two wrong answers, `missing-005` and `missing-034`, are slips in the moment.

| | All 160, runs 1, 2, 3 | Almost symmetrical |
|---|---:|---:|
| google/gemini-3.5-flash-lite | 125, 120, 128 | 20, 22, 23 |
| openai/gpt-6-luna | 144, 145, 145 | 35, 33, 34 |
| anthropic/claude-haiku-5-5 | 146, 151, 150 | 34, 38, 39 |

17 more answers were borderline and all 17 count as wrong. Claude read them. Six of them are gpt-6-luna losing exactly 0.5 when it adds up
the moments, 188 for 188.5 for example, with everything before that right.

**One answer the grader missed.** For `almost-003`, gpt-6.2-sol ended with `ANSWER: 25.333…, 26`. That is right, but the program that
reads the last line didn't know the three dots and wrote down "no answer". It knows them now, all stored replies were read again,
and this was the only one of 2,380 that changed. `raw.jsonl` still has the empty entry from the day of the run.

## What this doesn't show

- The three large models ran once. How much one run can move shows in gpt-6-luna: 31, 38 and 33 on the same 40 drawings.
- Three models get 158 or more, so the set says nothing about which of those three is better.
- Only the three small models were repeated, and only the three that had made the mistake saw the question mark.
- The 160 beams are the same in every run, so counts from several models can't simply be added up.
