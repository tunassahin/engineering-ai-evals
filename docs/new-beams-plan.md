# Plan: the missing dimension on 40 new beams, written before the run

Written on 26 December 2026. No model has seen these drawings.

On the 40 beams of seed 2028, three small models (Gemini 3.5 Flash-Lite, GPT-6 Luna, Claude Haiku 5.5) misplaced loads in 46 of 360 answers when one dimension had no number. That happened on 17 of the 40 beams, so a few of the beams carry much of the result. This run asks the same three models once about the 40 beams with a missing dimension of seed 2030 (`kaggle_run.compare(..., kind="missing", seed=2030)`): same generator, prompt and grading, nothing else changed.

Counted in the same way: a load is misplaced when the answer or the reply shows that a wrong length was used for the gap. The result is published whatever it is. If loads are misplaced in fewer than 5 of the 120 answers, the first result does not carry over to new beams, and this is said wherever the first number is given.

Four of these drawings, and four more with the number put back, are also shown to people at https://tunasahin.com/read-check/. People are asked only for the reaction at B, so for that comparison only the first number of a model counts.
