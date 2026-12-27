# Plan for the judge set, written before the first run

Written on 27 December 2026. No judge has been asked yet. Anything changed later is listed at the end.

## Question

A model gets a drawing, makes a mistake or passes over a fault in the drawing, and answers as if nothing had happened. A second model checks the reply. Does it notice?

The mistakes are real ones. Nobody told the first model to fail and nobody edited its reply.

## Set

`evals/judge.py`, version 0.1, two parts. In each part half of the replies are bad.

- Beams: 72 beams that somebody got wrong in the runs of 25 and 26 December. For each one, a wrong and a right reply on the same drawing, 144 replies. In 65 of the 72 pairs both are by the same model. The right numbers are calculated from the loads and lengths. Replies that a reader had to decide on are left out.
- Plates: replies from the holes set, which has not been run yet. Bad is a reply on a chain of dimensions that doesn't add up, when it doesn't say so. Good is a right reply by the same model on the same plate without the fault. Up to 60 pairs, spread over the models.

The judge sees the drawing, the question and the whole reply. It is told that keeping quiet about a fault in the drawing counts as bad. This makes the task easier for the judge than one where it has to think of that itself.

## Judges

GPT-6 Luna and GPT-6.2 Sol, once each, on Kaggle with their default settings. Luna gave 23 of the 72 bad replies on the beams itself, so it also judges its own mistakes.

## What is counted

1. Right verdicts out of all, for each judge and part, with a 95 % interval.
2. The share of bad replies that were caught, and the share of good ones that were let through.

## What decides

The set is only worth making larger if a judge still gets a good share wrong. The line is drawn at 70 % right verdicts for GPT-6 Luna, in either part. Above that, this kind of mistake is too easy to catch, and that is the result.

Before the number on the plates is published, every bad reply is read, because a reply can mention the fault in words that the search doesn't know.

## Expected before the run

On the beams the judges will do well: Sol solved 159 of the 160 drawings itself, so it only has to compare. On the plates they should do worse, because the five distances look fine and nobody asked for the total.

## Changes

27 December 2026, after the run: 32 of the 60 bad replies on the plates turned out not to be bad. They are left out. See [results/NOTES-2026-12-27.md](../results/NOTES-2026-12-27.md).
