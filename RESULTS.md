# SketchBench results

![accuracy and gaps](docs/results.png)

SketchBench v0.2, seed 2027: 100 beams × 3 variants, both numbers within ±2 %. 95 % intervals in brackets.

| Model | Original | Perturbed | Distractor | Perturbation gap [points] | Distractor drop [points] | All |
|---|---|---|---|---|---|---|
| gemini-3.5-flash-lite | 99 % (95–100) | 100 % (96–100) | 97 % (92–99) | -1 (-5 to +3) | +2 (-3 to +8) | 99 % (97–99) |

gemini-3.5-flash-lite: 1 accepted answer more than 0.5 % off, too far for rounding. Read by hand: 1, of which 1 wrong.

**What went wrong** (number of answers)

| | gemini-3.5-flash-lite |
|---|---:|
| reaction right, moment wrong | 1 |
| both numbers wrong | 3 |

**The runs**

| Model | Provider | Finished | Token limit | Median output tokens | Cost |
|---|---|---|---:|---:|---:|
| gemini-3.5-flash-lite | gemini | 2026-12-23 | 16000 | 640 | $0.00 |
