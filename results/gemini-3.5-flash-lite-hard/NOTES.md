# Gemini 3.5 Flash-Lite on the hard set, 23 and 24 December 2026: the 38 wrong answers, one by one

122 of 160. The grader alone says 124. Two answers were inside the ±2 % by luck and count as wrong
([`review.json`](review.json)).

| What happened | How many | Where |
|---|---:|---|
| called an almost symmetrical loading symmetrical | 17 | all `almost` |
| got the missing dimension wrong | 9 | all `missing` |
| slipped in the arithmetic | 9 | 7 `crowded`, 1 `almost`, 1 `missing` |
| used the wrong lever arm for one load | 2 | 1 `almost`, 1 `baselines` |
| skipped a step of the chain | 1 | `crowded` |

## Symmetry: 17 of the 19 wrong answers in `almost`

In 15 of these 17 the reply lists every load at its right distance from A. The drawing was read, and then not used.

- **Right reaction at B, then A = B (9):** 002, 006, 007, 010, 013, 015, 020, 033, 035. It takes moments about A, gets the right
  reaction at B, and then writes that A carries the same "by symmetry". Now the two reactions don't add up to the load. In
  `almost-013` they carry 36.8 kN of 40, and the moment comes out as 10 kN·m instead of 19.6.
- **Half the load to each support (7):** 005, 011, 022, 024, 026, 039, 040. In 022 and 026 the right reaction is already on
  paper (20.667 and 16.1 kN) and gets replaced. In 005 and 011 one load is also put in the wrong place, the symmetrical one.
- **Largest moment taken at mid-span (1):** 032. Both reactions are right.

In 11 of the 17 the moment is too low, which is the unsafe side. In the other six it is too high.

The replies to 26 of the 40 drawings mention symmetry, and 18 of those 26 are wrong (17 because of it, `almost-021` added wrong). Of the 14 that
don't, 1 is wrong. None of the 40 drawings is symmetrical.

## The missing dimension: 9 of the 10 wrong answers in `missing`

- **A neighbour's number moved into the gap (6):** 004, 005, 017, 025, 026, 033. The remaining loads shift along the beam. In four of them
  up to 2 m are left over before B, and the reply doesn't notice. In 017 it notices and puts the gap between the wrong loads.
- **Worked out wrong (2):** 031 takes 3.25 m for 4 m, 032 writes 7 − 1.75 = 5.75.
- **Repeated the dimension before the gap (1):** 040. It sees that the sum is 8.25 m and the beam is 8 m long, finds the right
  1 m on the way, and still goes on with 1.25 m.

## Arithmetic: 9

- **Added up wrong (4):** crowded-018 and crowded-028 make the beam 0.5 m too long, crowded-037 gets 290 for 292, almost-021 gets 151 for 147.
- **A moment worked out wrong (5):** crowded-021, 023, 030 and 033, and missing-039. In crowded-033 and missing-039 it writes down what to subtract and then doesn't subtract it.

## The rest: 3

- **Wrong lever arm (2):** `almost-014` and `baselines-012` measure a load's lever arm from B instead of from the section.
- **A step skipped (1):** `crowded-006` puts the last two loads one step too far, the last one on the support.

## What I expected and what I got

I had built `crowded` because short steps caught this model twice on the public set. That was not the problem here: only 1 of
its 8 mistakes there is about reading the chain, the other 7 are arithmetic with six loads. And drawings with dimensions from
both ends, where I expected trouble, were almost all right: 39 of 40.

`python -m evals.hard report` sorts the wrong answers by the numbers alone. It recognises 16 of the 17 symmetry mistakes and 4
of the 6 moved dimensions, and calls the rest "only the moment wrong" or "something else". The first version of that report also
matched misreadings within 2 %, and so blamed two arithmetic slips and a lever arm on a misread step. Now it has to fit to 0.5 %.

Every raw reply is in [`raw.jsonl`](raw.jsonl). One run, default settings, free tier: the daily limit stopped it after 137 drawings
and the last 23 ran the next morning. Another run would not give exactly the same mistakes.
