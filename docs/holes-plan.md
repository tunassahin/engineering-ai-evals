# Plan for the holes set, written before the first run

Written on 26 December 2026. No model has been asked yet. Anything changed later is listed at the end.

## Question

On beam drawings, small models put a neighbouring number into a gap in the dimension chain and don't say that a number is missing. Is that only so on beams? Here is a plate with a row of five holes. The question is how far each hole is from the left edge, so there is nothing to calculate but a sum, and the answer shows which length went into every step.

## Set

`python -m evals.holes build --n 40 --seed 2031`, version 0.1: 40 plates, each drawn four times, 160 drawings. All numbers there, one missing, the same with a question mark, and one wrong number, so that the chain doesn't add up to the overall length. Everything else on the sheet is the same, to the pixel. The last step of the chain is never the missing one, because no hole comes after it.

## Models

Gemini 3.5 Flash-Lite, GPT-6 Luna, Claude Haiku 5.5, Gemma 4 31B, GPT-6.2 Sol and Claude Sonnet 5.5, once each, on Kaggle with their default settings. Larger models follow if the quota allows. Every finished run is published.

## What is counted

1. Main number, for each model: right answers with all numbers minus right answers with one missing, plate by plate, with Newcombe's interval for paired proportions and an exact sign test. Right means all five distances within 0.5 mm.
2. What went into the gap when the answer was wrong: the next number, the one before, nothing, something else. The program reads this from the answer.
3. The same difference with the question mark in the gap.
4. For the chain that doesn't add up: how many replies say so. The program searches for words, and every one of these replies is read before the number is published.

Six models are compared, so a single p-value below 0.05 is weak evidence. The claim that the error also happens on plates needs at least two models with p below 0.01, or the three small models together putting a neighbour's number into the gap in at least 10 of 120 answers.

## What this can see

For a single model, p below 0.01 needs at least 8 plates lost to the gap. In a simulation of a model that is otherwise always right, a loss of 25 points is found eight times out of ten, one of 15 points only once in four. That is why the three small models also count together.

## Expected before the run

Fewer errors than on the beams: the question asks for positions, so the model has to go through the chain step by step, while on a beam the positions are only on the way to the answer. Few replies will say that the chain doesn't add up.

## People

Six of these drawings, three of them with a missing number, are also shown to people, with the same question: https://tunasahin.com/read-check/. The test doesn't tell them beforehand that a number can be missing. With ten people there are 30 such drawings. Even without a single mistake the share could then still be as high as 11 %, so a small group can't show that people are better, only what happened.

## Changes

Still 26 December 2026, before the first run: the section "What this can see" was added. The rules above are in `evals/plans.py`, which was written before the run as well.

27 December 2026, after the run: "says so" was given a definition while reading: the reply says that the dimensions don't agree, or gives both lengths next to each other without calling them equal. The count of neighbour's numbers now includes replies in which another step is wrong as well, 32 instead of 24 of 120. See [results/NOTES-2026-12-27.md](../results/NOTES-2026-12-27.md).
