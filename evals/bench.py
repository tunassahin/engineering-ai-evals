"""One command from nothing to a scored run.

    python -m evals.bench --provider anthropic --model claude-sonnet-5-5 --price 2,10

It builds the public dev set if it isn't there, asks for the API key if it
isn't in the environment (nothing is shown while you type, and the key is not
stored), tries a few tasks, says what the whole run will cost, and goes on
only after a yes. Run it again to resume.
"""

from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path

from . import hard, report, run_model, sketchbench


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    run_model.add_options(ap)
    ap.add_argument("--level", choices=("dev", "hard"), default="dev",
                    help="dev: 100 beams in 3 variants; hard: 4 kinds of tricky drawings, 40 each")
    ap.add_argument("--text", action="store_true", help="hard only: the same beams in words, without a drawing")
    ap.add_argument("--suite", help="folder (default sketchbench-<level>)")
    ap.add_argument("--n", type=int, help="beams (dev, tasks = 3n) or drawings of each kind (hard, tasks = 4n)")
    ap.add_argument("--seed", type=int, help="default 2027 for dev, 2028 for hard")
    ap.add_argument("--trial", type=int, default=5, help="tasks before the cost estimate")
    a = ap.parse_args(argv)
    if a.price is None:
        ap.error("--price is needed for the cost estimate: input,output in dollars per million tokens")

    tricky, words = a.level == "hard", "-text" if a.text else ""
    if words and not tricky:
        ap.error("--text goes with --level hard")
    suite = Path(a.suite or f"sketchbench-{a.level}{words}")
    n, seed = a.n or (40 if tricky else 100), a.seed if a.seed is not None else (2028 if tricky else 2027)
    if not (suite / "key.json").exists():
        print(f"Building {(4 if tricky else 3) * n} tasks in {suite}/ ...", flush=True)
        hard.write_suite(n, seed, suite, a.text) if tricky else sketchbench.write_suite(n, seed, suite)
    total = len((suite / "prompts.jsonl").read_text().splitlines())

    name = run_model.KEYS[a.provider]
    if not os.environ.get(name):
        os.environ[name] = getpass.getpass(f"{name} (nothing is shown while you type): ").strip()
    out = Path(a.out or f"results/{a.model.replace('/', '_')}{'-hard' if tricky else ''}{words}")
    kw = dict(workers=a.workers, rpm=a.rpm, max_tokens=a.max_tokens, price=a.price,
              meta={"provider": a.provider, "model": a.model, "base_url": run_model.base_url(a.provider)})
    ask = run_model.PROVIDERS[a.provider](a.model, a.max_tokens)

    rows = run_model.read_raw(out / "raw.jsonl")
    if len(rows) < a.trial:
        print(f"\nTrial: {a.trial} tasks")
        run_model.run(suite, out, ask, limit=a.trial - len(rows), max_cost=a.max_cost, **kw)
        rows = run_model.read_raw(out / "raw.jsonl")
    if not rows:
        raise SystemExit("The trial gave no replies.")
    cut, none = sum(bool(r["truncated"]) for r in rows), sum(r["parsed"] is None for r in rows)
    if cut:
        print(f"{cut} of {len(rows)} replies were cut off: use a higher --max-tokens.")
    elif none > len(rows) / 2:
        print(f"{none} of {len(rows)} replies have no ANSWER line: look at {out}/raw.jsonl before going on.")

    left = total - len({r["id"] for r in rows if not (r["truncated"] and a.max_tokens > (r["max_tokens"] or 0))})
    if left:
        spent = run_model.cost(rows, a.price)
        more = spent / len(rows) * left
        cap = a.max_cost if a.max_cost is not None else round(spent + 2 * more + 0.05, 2)
        print(f"\nSpent so far ${spent:.2f}. The other {left} tasks: about ${more:.2f} "
              f"(the run stops by itself at ${cap:.2f}).")
        if input("Go on? [y/N] ").strip().lower() not in ("y", "yes", "e", "evet"):
            print("Stopped. The same command goes on from here.")
            return
        run_model.run(suite, out, ask, max_cost=cap, **kw)

    if tricky:
        print("\n" + hard.markdown([hard.HardRun(out, suite)]) + "\n\nDone.")
        return
    r = report.Run(out, suite)
    if r.bases:
        print("\n" + report.markdown([r]))
    if r.complete:
        print("\nDone. For the table and the figure of all runs:\n"
              f"  python -m evals.report {suite} results/*/ --write")


if __name__ == "__main__":
    main()
