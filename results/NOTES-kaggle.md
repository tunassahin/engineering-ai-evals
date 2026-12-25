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

## What this doesn't show

- Each model ran once. Another run would not give the same mistakes.
- Three models get 158 or more, so the set says nothing about which of those three is better.
- Whether the drawing causes the symmetry mistakes. The same beams in words will tell.
