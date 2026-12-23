# Gemini 3.5 Flash-Lite, 23 December 2026: the three wrong answers, read by hand

All three beams were solved in their other two variants, so the model can do them; it slipped.

| Task | What it did | Effect |
|---|---|---|
| `sb2027-0018` | left out the last dimension, 0.5 m between the 12 kN load and B | took the load to sit on the support and the span as 5.5 m instead of 6 |
| `sb2027-0097-d` | counted a 0.5 m step twice | moved the 10 kN load to 7.5 m and the 12 kN load onto the support |
| `sb2027-0005-d` | called loads 1.5 m and 2 m from the ends "completely symmetrical" | split the load equally: 10 kN instead of 9.375 |

Two of the three are misread 0.5 m dimensions next to a support. Three errors are too few for a rate, but it is a specific
thing to test next: figures with many short, chained dimensions.

Every raw reply is in [`raw.jsonl`](raw.jsonl). One run, default
settings, free tier.
