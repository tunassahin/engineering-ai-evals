# SketchBench in lmms-eval

[lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) runs one model on many benchmarks. The folder [`sketchbench`](sketchbench) adds this one to it: copy it into `lmms_eval/tasks/` and run `--tasks sketchbench`.

The scorer is a copy of the parser and the ±2 % check in `evals/`. [`tests/test_lmms_eval.py`](../../tests/test_lmms_eval.py) compares the two on every reply in `results/`.

`kaggle.sh` runs it in a Kaggle Benchmarks notebook, with the models that Kaggle offers there.

[`run-2026-12-26`](run-2026-12-26) is one such run with Gemini 3.5 Flash-Lite, 40 items per task: the log, the scores and every reply.
