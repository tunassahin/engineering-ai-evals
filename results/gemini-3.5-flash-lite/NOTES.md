# Gemini 3.5 Flash-Lite, 23 December 2026: the wrong answers, read by hand

All four beams were solved in their other two variants, so the model can do them; it slipped.

| Task | What it did | Effect |
|---|---|---|
| `sb2027-0018` | left out the last dimension, 0.5 m between the 12 kN load and B | took the load to sit on the support and the span as 5.5 m instead of 6 |
| `sb2027-0097-d` | counted a 0.5 m step twice | moved the 10 kN load to 7.5 m and the 12 kN load onto the support |
| `sb2027-0005-d` | called loads 1.5 m and 2 m from the ends "completely symmetrical" | split the load equally: 10 kN instead of 9.375 |
| `sb2027-0059-d` | worked out 22.75 and 23 kN·m under two loads, then named 22.75 as the largest | moment 1.1 % too low |

The last one was added on 24 December. It is inside the ±2 % tolerance, so the grader had counted it as right and I had
published 297 of 300. A person now has to read every accepted answer that is more than 0.5 % off; this was the only one
([`review.json`](review.json)). The score is 296 of 300.

Two of the four are misread 0.5 m dimensions next to a support. Four errors are too few for a rate, but it is a specific
thing to test next: figures with many short, chained dimensions.

Every raw reply is in [`raw.jsonl`](raw.jsonl). One run, default
settings, free tier.
