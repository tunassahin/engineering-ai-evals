"""SketchBench hard on Kaggle Benchmarks, with the models that Kaggle offers there.

In a notebook from https://www.kaggle.com/benchmarks/tasks/new, with the internet switched on:

    !pip install -q matplotlib==3.11.2                    # draws the beams; Kaggle does not have it
    !pip install -q --no-deps git+https://github.com/tunassahin/engineering-ai-evals@<commit>
    from evals import kaggle_run
    kaggle_run.models()                                   # what can be tested here
    kaggle_run.compare(["<model>", "<model>"], limit=3)   # a trial
    kaggle_run.compare(["<model>", "<model>"])            # goes on from the trial
    kaggle_run.compare(["<model>"], text=True)            # the same beams in words
    kaggle_run.compare(["<model>"], kind="missing")       # only the 40 with a missing dimension
    kaggle_run.compare(["<model>"], marked=True)          # the same 40, "?" in the gap

Every reply is kept in the format of `run_model`, so `evals.hard report` scores a
run from here like any other. The folder `results` ends up in the notebook's
output as results.zip. No API key is needed: the notebook brings its own access,
and Kaggle counts the calls against your quota.
"""

# no "from __future__ import annotations" here: Kaggle reads the return type of a task to know how to score it
import base64
import contextvars
import json
import queue
import shutil
import threading
import time
from pathlib import Path

from . import compare as versus
from . import hard, run_model


def _bench():
    try:
        import kaggle_benchmarks
    except ImportError:
        raise SystemExit("kaggle_benchmarks is missing: open the notebook from "
                         "https://www.kaggle.com/benchmarks/tasks/new") from None
    return kaggle_benchmarks


def _within(seconds: float, f, *args):
    """f(*args), or TimeoutError: a request that never comes back must not hold up the night."""
    box = queue.SimpleQueue()

    def go():
        try:
            box.put((f(*args), None))
        except BaseException as e:
            box.put((None, e))
    threading.Thread(target=go, daemon=True).start()
    try:
        value, error = box.get(timeout=seconds)
    except queue.Empty:
        raise TimeoutError(f"no answer within {seconds:g} s") from None
    if error:
        raise error
    return value


def ask_with(llm, retries: int = 4, wait: float = 10, patience: float = 480) -> run_model.Ask:
    """The model that Kaggle hands over, as an `Ask`. Every task is a conversation of its own.

    Errors are tried again `retries` times, silence for `patience` seconds only once, and a
    model that isn't there (or refuses the request as such) not at all.
    """
    from kaggle_benchmarks import chats
    from kaggle_benchmarks.content_types import images
    here = contextvars.copy_context()          # worker threads start without the notebook's context

    def once(prompt: str, png: bytes | None) -> run_model.Reply:
        with chats.new("beam") as chat:
            figure = {"image": images.from_base64(base64.b64encode(png), "png")} if png else {}
            text = llm.prompt(prompt, temperature=None, **figure)      # None: the model's own setting
            u = chat.usage
        return run_model.Reply(text or "", model=llm.name, tokens_in=u.input_tokens or 0, tokens_out=u.output_tokens or 0)

    def ask(prompt: str, png: bytes | None) -> run_model.Reply:
        silent, more = 0, " Run the same cell again to go on."
        for attempt in range(retries + 1):
            try:
                reply = _within(patience, here.copy().run, once, prompt, png)
                if reply.text.strip():
                    return reply
                problem = "empty reply"        # the proxy sometimes returns no choices
            except TimeoutError as e:
                problem, silent = e, silent + 1
                if silent > 1:
                    break
            except Exception as e:             # whatever the provider behind the proxy raises
                problem = e
                if getattr(e, "status_code", None) in (400, 401, 403, 404):
                    more = " Not tried again."
                    break
            if attempt < retries:
                time.sleep(wait * 2 ** attempt)
        raise SystemExit(f"{llm.name}: {problem}.{more}")
    return ask


def models() -> list[str]:
    """The names that `compare` takes."""
    names = sorted(_bench().llms)
    print("\n".join(names) or "No models here: is this a Benchmarks notebook?")
    return names


def run(llm, *, text: bool = False, marked: bool = False, n: int = 40, seed: int = 2028, limit: int | None = None,
        workers: int = 4, folder: str | Path = ".", kind: str | None = None) -> hard.HardRun:
    """One model on the whole set, on one `kind` of beam, or on up to `limit` more tasks. Goes on where it stopped."""
    if kind not in (None, *hard.KINDS):
        raise ValueError(f"kind is one of {', '.join(hard.KINDS)}")
    folder = Path(folder)
    suite = folder / hard.SUITES[2 if marked else text]
    if not (suite / "key.json").exists():
        hard.write_suite(n, seed, suite, text, marked=marked)
    out = folder / "results" / f"{llm.name.replace('/', '_')}-hard{'-text' if text else '-marked' if marked else ''}"
    only = {t.id for t in hard.build_hard(n, seed) if t.variant == kind} if kind else None
    run_model.run(suite, out, ask_with(llm), limit=limit, workers=workers, only=only,
                  meta={"provider": "kaggle", "model": llm.name})
    return hard.HardRun(out, suite)


def compare(names: list[str], **options) -> None:
    """Several models after another, then one table and results.zip. A model that fails doesn't stop the others."""
    llms, runs = _bench().llms, []
    if unknown := [m for m in names if m not in llms]:
        raise SystemExit(f"not offered here: {', '.join(unknown)}. See kaggle_run.models().")
    for m in names:
        print(f"\n== {m}", flush=True)
        try:
            runs.append(r := run(llms[m], **options))
            if n := len(r.rows):
                print(f"{n} of {len(r.tasks)} answered, {r.meta['tokens_out'] // n} output tokens each")
        except SystemExit as e:
            print(e)
    folder = Path(options.get("folder", "."))
    if runs:
        print("\n" + hard.markdown(runs))
        if done := versus.pairs(versus.load((folder / "results").iterdir())):
            print("\n" + versus.markdown(done))          # once a model has seen the beams both ways
        print("\nAll replies:", shutil.make_archive(str(folder / "results"), "zip", folder, "results"))


def task(text: bool = False):
    """The set as one Kaggle task, scored with the share of right answers, for a public leaderboard there."""
    def score(llm) -> float:
        r = run(llm, text=text)
        if not r.complete:
            raise RuntimeError(f"only {len(r.rows)} of {len(r.tasks)} tasks were answered")
        kinds = {k: sum(ok for i, ok in r.right.items() if r.tasks[i].variant == k) for k in hard.KINDS}
        print(json.dumps(kinds))
        return sum(r.right.values()) / len(r.right)

    name = "SketchBench hard" + (" in words" if text else "")
    return _bench().task(name=name, description="160 beam drawings built around ways to misread a figure: "
                         "reaction at B and largest bending moment, both within 2 %.")(score)
