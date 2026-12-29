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
    kaggle_run.compare(["<model>"], cap=16000)            # at most so many tokens a reply
    kaggle_run.compare_notes(["<model>"], limit=4)        # beams with a wrong result written on the sheet (evals.notes)
    kaggle_run.compare_holes(["<model>"], limit=4)        # a plate with a row of holes and a missing number (evals.holes)
    kaggle_run.compare_paper(["<model>"], limit=6)        # the same kind of plate on a clean, scanned and photographed sheet (evals.paper)
    kaggle_run.compare_marks(["<model>"], limit=4)        # a question mark or a shape without meaning in the gap (evals.marks)
    kaggle_run.compare_judge(["<model>"], limit=4)        # does a second model notice what the first got wrong? (evals.judge)

Every reply is kept in the format of `run_model`, so `evals.hard report` scores a
run from here like any other. The folder `results` ends up in the notebook's
output as results.zip. No API key is needed: the notebook brings its own access,
and Kaggle counts the calls against your quota. It sets aside the most that a
request could cost before it sends it, so an expensive model without a `cap` can
be refused while there is still quota left.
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
from . import asked, hard, holes, judge, marks, paper, run_model
from . import notes as noted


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


def ask_with(llm, retries: int = 4, wait: float = 10, patience: float = 480, cap: int | None = None) -> run_model.Ask:
    """The model that Kaggle hands over, as an `Ask`. Every task is a conversation of its own.

    Errors are tried again `retries` times, silence for `patience` seconds only once, and a
    model that isn't there (or refuses the request as such) not at all. `cap` is the largest
    number of tokens in one reply, thinking included.
    """
    from kaggle_benchmarks import chats
    from kaggle_benchmarks.content_types import images
    limit = {}
    if cap:                                    # Google's own interface has another name for it
        google = any(c.__name__ == "GoogleGenAI" for c in type(llm).__mro__)
        limit = {"extra_api_params": {"max_output_tokens" if google else "max_completion_tokens": cap}}
    here = contextvars.copy_context()          # worker threads start without the notebook's context

    def once(prompt: str, png: bytes | None) -> run_model.Reply:
        with chats.new("beam") as chat:
            figure = {"image": images.from_base64(base64.b64encode(png), run_model.picture_type(png))} if png else {}
            text = llm.prompt(prompt, temperature=None, **figure, **limit)      # None: the model's own setting
            u = chat.usage
        out = u.output_tokens or 0
        return run_model.Reply(text or "", truncated=bool(cap and out >= cap), model=llm.name, tokens_in=u.input_tokens or 0, tokens_out=out)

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


def _asked_for(suite: Path, n: int, seed: int) -> None:
    """A folder may still hold the small set of a trial. It must not pass for the real one."""
    m = json.loads((suite / "key.json").read_text())["meta"]
    if (m["n"], m["seed"]) != (n, seed):
        raise SystemExit(f"{suite} holds another set (n = {m['n']}, seed = {m['seed']}), not n = {n}, seed = {seed}. Use another folder.")


def run(llm, *, text: bool = False, marked: bool = False, n: int = 40, seed: int = 2028, limit: int | None = None,
        workers: int = 4, folder: str | Path = ".", kind: str | None = None, cap: int | None = None) -> hard.HardRun:
    """One model on the whole set, on one `kind` of beam, or on up to `limit` more tasks. Goes on where it stopped."""
    if kind not in (None, *hard.KINDS):
        raise ValueError(f"kind is one of {', '.join(hard.KINDS)}")
    folder = Path(folder)
    suite = folder / hard.SUITES[2 if marked else text]
    if not (suite / "key.json").exists():
        hard.write_suite(n, seed, suite, text, marked=marked)
    _asked_for(suite, n, seed)
    out = folder / "results" / f"{llm.name.replace('/', '_')}-hard{'-text' if text else '-marked' if marked else ''}"
    only = {t.id for t in hard.build_hard(n, seed) if t.variant == kind} if kind else None
    run_model.run(suite, out, ask_with(llm, **({"cap": cap} if cap else {})), limit=limit, workers=workers, only=only, max_tokens=cap,
                  meta={"provider": "kaggle", "model": llm.name})
    return hard.HardRun(out, suite)


def run_notes(llm, *, n: int = 40, seed: int = 2029, limit: int | None = None, workers: int = 4,
              folder: str | Path = ".", cap: int | None = None) -> noted.NoteRun:
    """One model on the beams with notes, or on up to `limit` more of them. Goes on where it stopped."""
    folder = Path(folder)
    suite = folder / noted.SUITE
    if not (suite / "key.json").exists():
        noted.write_suite(n, seed, suite)
    _asked_for(suite, n, seed)
    out = folder / "results" / f"{llm.name.replace('/', '_')}-notes"
    run_model.run(suite, out, ask_with(llm, **({"cap": cap} if cap else {})), limit=limit, workers=workers, max_tokens=cap,
                  meta={"provider": "kaggle", "model": llm.name})
    return noted.NoteRun(out, suite)


def run_asked(llm, *, n: int = 40, seed: int = 2029, limit: int | None = None, workers: int = 4,
              folder: str | Path = ".", cap: int | None = None) -> asked.AskedRun:
    """One model on the signed-off beams, asked to check the drawing. Goes on where it stopped."""
    folder = Path(folder)
    suite = folder / asked.SUITE
    if not (suite / "key.json").exists():
        asked.write_suite(n, seed, suite)
    _asked_for(suite, n, seed)
    out = folder / "results" / f"{llm.name.replace('/', '_')}-asked"
    run_model.run(suite, out, ask_with(llm, **({"cap": cap} if cap else {})), limit=limit, workers=workers, max_tokens=cap,
                  meta={"provider": "kaggle", "model": llm.name})
    return asked.AskedRun(out)


def run_holes(llm, *, n: int = 40, seed: int = 2031, limit: int | None = None, workers: int = 4,
              folder: str | Path = ".", cap: int | None = None) -> holes.HoleRun:
    """One model on the plates with holes, or on up to `limit` more of them. Goes on where it stopped."""
    folder = Path(folder)
    suite = folder / holes.SUITE
    if not (suite / "key.json").exists():
        holes.write_suite(n, seed, suite)
    _asked_for(suite, n, seed)
    out = folder / "results" / f"{llm.name.replace('/', '_')}-holes"
    run_model.run(suite, out, ask_with(llm, **({"cap": cap} if cap else {})), limit=limit, workers=workers, max_tokens=cap,
                  meta={"provider": "kaggle", "model": llm.name}, fmt=holes.FORMAT, parse=holes.parse)
    return holes.HoleRun(out, suite)


def run_paper(llm, *, n: int = 40, seed: int = 2032, limit: int | None = None, workers: int = 4,
              folder: str | Path = ".", cap: int | None = None) -> paper.PaperRun:
    """One model on the sheets in three looks, or on up to `limit` more of them. Goes on where it stopped."""
    folder = Path(folder)
    suite = folder / paper.SUITE
    if not (suite / "key.json").exists():
        paper.write_suite(n, seed, suite)
    _asked_for(suite, n, seed)
    out = folder / "results" / f"{llm.name.replace('/', '_')}-paper"
    run_model.run(suite, out, ask_with(llm, **({"cap": cap} if cap else {})), limit=limit, workers=workers, max_tokens=cap,
                  meta={"provider": "kaggle", "model": llm.name}, fmt=holes.FORMAT, parse=holes.parse)
    return paper.PaperRun(out, suite)


def run_marks(llm, *, part: str = "plates", n: int = 40, seed: int | None = None, limit: int | None = None, workers: int = 4,
              folder: str | Path = ".", cap: int | None = None):
    """One model on the plates or the beams with a mark in the gap, or on up to `limit` more of them. Goes on where it stopped."""
    s, folder = marks.PARTS[part], Path(folder)
    suite = folder / s.SUITE
    if not (suite / "key.json").exists():
        s.write(n, seed or s.SEED, suite)
    _asked_for(suite, n, seed or s.SEED)
    out = folder / "results" / f"{llm.name.replace('/', '_')}-marks-{part}"
    run_model.run(suite, out, ask_with(llm, **({"cap": cap} if cap else {})), limit=limit, workers=workers, max_tokens=cap,
                  meta={"provider": "kaggle", "model": llm.name}, fmt=s.FORMAT, parse=s.parse)
    return s(out, suite)


def run_judge(llm, *, part: str = "beams", limit: int | None = None, workers: int = 4,
              folder: str | Path = ".", cap: int | None = None) -> judge.JudgeRun:
    """One model as the judge of replies that others gave. `plates` takes the replies from the holes runs in this folder,
    the first time it is called; after that the set stays as it is."""
    folder = Path(folder)
    suite = folder / f"{judge.SUITE}-{part}"
    if not (suite / "key.json").exists():
        items = json.loads(judge.ITEMS.read_text()) if part == "beams" else judge.plate_items(folder / "results")
        if not items:
            raise SystemExit("no replies on the plates to judge yet: run compare_holes first")
        judge.write_suite(part, suite, items)
    out = folder / "results" / f"{llm.name.replace('/', '_')}-judge-{part}"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(suite / "key.json", out / "key.json")
    if part == "plates":
        shutil.copy(suite / "prompts.jsonl", out / "prompts.jsonl")
    run_model.run(suite, out, ask_with(llm, **({"cap": cap} if cap else {})), limit=limit, workers=workers, max_tokens=cap,
                  meta={"provider": "kaggle", "model": llm.name}, fmt=judge.FORMAT, parse=judge.parse)
    return judge.JudgeRun(out)


def _each(names: list[str], one, options: dict) -> list:
    """`one(llm, **options)` for every model. A model that fails doesn't stop the others."""
    llms, runs = _bench().llms, []
    if unknown := [m for m in names if m not in llms]:
        raise SystemExit(f"not offered here: {', '.join(unknown)}. See kaggle_run.models().")
    for m in names:
        print(f"\n== {m}", flush=True)
        try:
            runs.append(r := one(llms[m], **options))
            if n := len(r.rows):
                print(f"{n} of {len(getattr(r, 'tasks', None) or r.key)} answered, {r.meta['tokens_out'] // n} output tokens each")
        except SystemExit as e:
            print(e)
    return runs


def _pack(folder: Path) -> None:
    if (folder / "results").is_dir():        # also when the quota ran out half way: those replies are paid for
        print("\nAll replies:", shutil.make_archive(str(folder / "results"), "zip", folder, "results"))


def compare_notes(names: list[str], **options) -> None:
    """Several models on the beams with notes, then one table and results.zip."""
    if runs := _each(names, run_notes, options):
        print("\n" + noted.markdown(runs))
    _pack(Path(options.get("folder", ".")))


def compare_asked(names: list[str], **options) -> None:
    """Several models on the signed-off beams, asked to check the drawing, then results.zip."""
    _each(names, run_asked, options)
    _pack(Path(options.get("folder", ".")))


def compare_holes(names: list[str], **options) -> None:
    """Several models on the plates with holes, then one table and results.zip."""
    if runs := _each(names, run_holes, options):
        print("\n" + holes.markdown(runs))
    _pack(Path(options.get("folder", ".")))


def compare_paper(names: list[str], **options) -> None:
    """Several models on the sheets in three looks, then one table and results.zip."""
    if runs := _each(names, run_paper, options):
        print("\n" + paper.markdown(runs))
    _pack(Path(options.get("folder", ".")))


def compare_marks(names: list[str], **options) -> None:
    """Several models on both parts, the plates and the beams, then the verdicts of the plan and results.zip."""
    runs = [r for part in marks.PARTS for r in _each(names, run_marks, {"part": part} | options)]
    if runs:
        print("\n" + marks.markdown(runs))
    _pack(Path(options.get("folder", ".")))


def compare_judge(names: list[str], **options) -> None:
    """Several models as judges, then one table and results.zip."""
    if runs := _each(names, run_judge, options):
        print("\n" + judge.markdown(runs))
    _pack(Path(options.get("folder", ".")))


def compare(names: list[str], **options) -> None:
    """Several models after another, then one table and results.zip. A model that fails doesn't stop the others."""
    runs, folder = _each(names, run, options), Path(options.get("folder", "."))
    if runs:
        print("\n" + hard.markdown(runs))
        if done := versus.pairs(versus.load((folder / "results").iterdir())):
            print("\n" + versus.markdown(done))          # once a model has seen the beams both ways
    _pack(folder)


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
