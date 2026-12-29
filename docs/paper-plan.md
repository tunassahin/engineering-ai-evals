# Plan for the paper set, written before the first run

Written on 26 December 2026. No model has been asked yet. Anything changed later is listed at the end.

## Question

All drawings so far are perfectly clean computer pictures. In a workshop a drawing is often a printed sheet, scanned or photographed with a phone. Does a model overlook a missing dimension more often there, or less often, because it takes a closer look?

## Set

`python -m evals.paper build --n 40 --seed 2032`, version 0.1: 40 new plates with a row of five holes, on an A4 sheet with a frame and a title block. Every plate comes with all numbers and with one missing, each in three looks, 240 pictures:

- the clean sheet;
- printed and scanned in grey: slightly turned, soft, with specks and a streak;
- printed, folded and photographed at an angle, with a shadow and warm light.

![One plate in the three looks, with a missing number](paper-looks.jpg)

**The looks are computed.** Nothing was printed, so the set can say something about blur, noise, slant and light, and nothing about handwriting, coffee or a real phone. The same plate gets the same turn, light and noise with and without the number.

## Can the numbers be read at all?

Checked before the plan was finished. Every one of the 560 numbers along the plate on the scanned and photographed sheets was compared with clean prints of all numbers in the set, and each one looks most like the right number. A first version of the scan sometimes printed so fat that a 60 looked like an 80; that was made milder.

## Models

Gemini 3.5 Flash-Lite, GPT-6 Luna and Claude Haiku 5.5, the three that made the error on the beams, once each, on Kaggle with their default settings. Every finished run is published. Larger models only if the quota allows, and they don't count towards the verdicts.

## What is counted

1. For each of the two looks: how often a neighbour's number goes into the gap, against the clean sheet of the same plates. The three models are added up for each plate first, then an exact sign test over the 40 plates. Two looks are compared, so a difference counts below p = 0.025.
2. Whether the error is there on a photographed sheet at all: at least 10 of 120 answers.
3. Right answers with all numbers there, for each look. If fewer than 90 % are right, the look is hard to read as such, and the first number says little about the gap.
4. Reported without a verdict: how many replies mention the missing number, and how many call something hard to read. Both come from a search for words.

## What this can see

In a simulation in which some plates are harder than others, a rise from 5 to 20 % is found eight times out of ten, and so is one from 13 to 33 %. A rise of 5 points is rarely found.

## Known already

Photographed pages cost models accuracy: in [DocPTBench](https://arxiv.org/abs/2511.18434) popular models lose 18 % on average when they have to transcribe them. [Seeing vs. Counting](https://arxiv.org/abs/2611.08998) degrades its synthetic drawings in a similar way, with slant, blur, noise and uneven light. Lower accuracy on paper would therefore be nothing new. What happens to a number that isn't there is the open point.

## Expected before the run

With all numbers there hardly any loss, because the numbers are large and the sheet is almost empty. In the gap about the same error as on the clean sheet.

## Changes

29 December 2026, decided before the run and written down here after it: GPT-6 Luna got a limit of 16,000 tokens a reply, because Kaggle sets aside the most a reply could cost. Nothing else changed.
