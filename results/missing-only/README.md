# Large models, only the 40 drawings with a missing dimension

Asked on Kaggle on 26 December 2026, one run each, the same files as `results/*/`. The other 120 drawings of the hard set were not
asked, so these runs are not in the tables. GPT-6.3 Astra had a cap of 16,000 tokens a reply, because Kaggle's quota sets aside the
most that a request can cost. Grok 4.7 ran out of quota after 30 replies and got the other
10 on 27 December, and then all 40 drawings again with a question mark in the gap.

| Model | Right of 40 | Loads misplaced because of the gap |
|---|---:|---:|
| google/gemini-4-neon | 40 | 0 |
| anthropic/claude-opus-5-5 | 40 | 0 |
| openai/gpt-6.3-astra | 40 | 0 |
| xai/grok-4.7 | 34 | **6** |
| xai/grok-4.7, "?" in the gap | 39 | 0 |

So it isn't only a matter of small models. All six times Grok puts the next number into the gap (`missing-004`, `005`, `008`, `026`, `035`,
`040`), and none of the six replies says that a number is missing. In `026` and `040` it sees that the lengths don't fill the span and gives the
rest to the last step, which has a number of its own. In `008` it takes the sum of its lengths as the span, 7.25 m instead of the 9 m in the
drawing. In five of the six the largest moment comes out too low, by up to 21 %. In many of its right replies it works the gap out in so many
words. With the question mark it is right about the loads all 40 times. The one reply that doesn't count, `001`, ends in fractions
(`ANSWER: 193/9, 857/18`) where numbers were asked for; the values are right.

One run each, so 6 of 40 is a rough number (7–29 %), and 0 of 40 doesn't mean never (up to 9 %). Claude read the replies.
