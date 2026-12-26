"""Inspect AI and Kaggle Benchmarks, with models played on this computer. Skipped where they are not installed."""

import hashlib
import json
import os

import pytest

from evals import hard, run_model

N, SEED = 2, 5


def truth(tasks, **by):
    """What a model that reads everything right would reply; `by` changes the answer for a kind."""
    def reply(t):
        a = by.get(t.variant, lambda t: t.answers)(t)
        return f"Working...\nANSWER: {a[0]:.3f}, {a[1]:.3f}"
    return reply


def half(t):
    return hard.misreadings(t)["called it symmetrical"][0]


@pytest.fixture
def tasks():
    return {t.id: t for t in hard.build_hard(N, SEED)}


@pytest.mark.parametrize("text", [False, True])
def test_inspect(tasks, text, tmp_path, monkeypatch):
    pytest.importorskip("inspect_ai")
    import tiktoken

    class Words:                                     # the played model counts its tokens; a test shouldn't download a vocabulary
        def encode(self, s, **kw): return s.split()
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: Words())
    from inspect_ai import eval as run_eval
    from inspect_ai.model import ModelOutput, get_model

    from evals.inspect_task import sketchbench_hard
    task = sketchbench_hard(n=N, seed=SEED, text=text)
    reply = truth(tasks, almost=half)
    for s in task.dataset:                           # the figure is there exactly when it should be, and nothing gives the task away
        kinds = [c.type for c in s.input[0].content]
        assert kinds == (["text"] if text else ["image", "text"])
        assert s.id not in s.input[0].content[-1].text
    order = [reply(tasks[s.id]) for s in task.dataset]
    model = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("mockllm/model", r) for r in order])
    log = run_eval(task, model=model, log_dir=str(tmp_path), max_samples=1, display="none")[0]
    assert log.status == "success"
    got = {k: m.value for s in log.results.scores for k, m in s.metrics.items()}
    assert got["accuracy"] == pytest.approx(0.75)
    assert got["almost"] == 0 and got["crowded"] == got["baselines"] == got["missing"] == 1


@pytest.mark.parametrize("text", [False, True])
def test_kaggle(tasks, text, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BENCHMARK_MODE", "TESTING")
    monkeypatch.chdir(tmp_path)
    kbench = pytest.importorskip("kaggle_benchmarks")
    from kaggle_benchmarks.actors.llms import LLMResponse

    from evals import kaggle_run
    suite = hard.write_suite(N, SEED, tmp_path / hard.SUITES[text], text)
    lines = [json.loads(x) for x in (suite / "prompts.jsonl").read_text().splitlines()]
    find = {(x["prompt"] if text else hashlib.sha256((suite / x["image"]).read_bytes()).hexdigest()): tasks[x["id"]] for x in lines}

    class Fake(kbench.LLMChat):
        def __init__(self, name, reply, fail=0, broken=False):
            super().__init__(name=name)
            self.reply, self.fail, self.broken, self.calls = reply, fail, broken, []

        def invoke(self, messages, system=None, **kw):
            if self.broken:
                raise RuntimeError("quota")
            if self.fail:
                self.fail -= 1
                return LLMResponse(content="")
            self.calls.append(kw)
            prompt = messages[-1].content.removesuffix(run_model.FORMAT)
            assert len(messages) == (1 if text else 2)       # nothing from the task before
            if text:
                key = prompt
            else:
                import base64
                key = hashlib.sha256(base64.b64decode(messages[0].content.b64_string)).hexdigest()
            return LLMResponse(content=self.reply(find[key]), meta={"input_tokens": 10, "output_tokens": 5})

    good, odd = Fake("lab/good", truth(tasks), fail=2), Fake("lab/odd", truth(tasks, almost=half))
    monkeypatch.setattr(kbench, "llms", {"lab/good": good, "lab/odd": odd, "lab/broken": Fake("lab/broken", None, broken=True)})
    monkeypatch.setattr(kaggle_run.time, "sleep", lambda s: None)
    assert kaggle_run.models() == ["lab/broken", "lab/good", "lab/odd"]
    kaggle_run.compare(["lab/good"], text=text, n=N, seed=SEED, limit=3)
    assert len(good.calls) == 3
    kaggle_run.compare(["lab/good", "lab/broken", "lab/odd"], text=text, n=N, seed=SEED)
    assert len(good.calls) == 8                      # it went on, it didn't start again
    out = capsys.readouterr().out
    assert "lab/broken: quota" in out
    end = "-hard-text" if text else "-hard"
    r = hard.HardRun(tmp_path / "results" / f"lab_good{end}", suite)
    assert r.complete and all(r.right.values()) and r.meta["tokens_in"] == 80
    r = hard.HardRun(tmp_path / "results" / f"lab_odd{end}", suite)
    assert sum(r.right.values()) == 6 and {r.slip(i) for i, ok in r.right.items() if not ok} == {"called it symmetrical"}
    (tmp_path / "results.zip").unlink()                 # a model that stops half way still leaves its replies in the zip
    kaggle_run.compare(["lab/broken"], text=text, n=N, seed=SEED)
    assert (tmp_path / "results.zip").exists()
    with pytest.raises(SystemExit, match="not offered"):
        kaggle_run.compare(["nobody/nothing"])


def test_kaggle_with_a_question_mark(tmp_path, monkeypatch):
    pytest.importorskip("kaggle_benchmarks")
    monkeypatch.chdir(tmp_path)
    from evals import compare, kaggle_run
    asked = []
    monkeypatch.setattr(kaggle_run, "ask_with", lambda llm: lambda prompt, png: asked.append(png) or kaggle_run.run_model.Reply("ANSWER: 1, 2", model="lab/m"))

    class Model:
        name = "lab/m"
    r = kaggle_run.run(Model, marked=True, n=N, seed=SEED)
    assert r.folder.name == "lab_m-hard-marked" and r.complete and r.marked and len(asked) == N and all(asked)
    assert compare.pairs([r]) == [] and "question mark" in hard.markdown([r])
    r = kaggle_run.run(Model, kind="missing", n=N, seed=SEED)
    assert not r.complete and {r.tasks[i].variant for i in r.rows} == {"missing"} and len(r.rows) == N
    r = kaggle_run.run(Model, n=N, seed=SEED)                # the rest later, without asking the first ones again
    assert r.complete and len(asked) == N + 4 * N
    with pytest.raises(ValueError, match="kind"):
        kaggle_run.run(Model, kind="mising", n=N, seed=SEED)


def test_kaggle_task_score(tasks, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kbench = pytest.importorskip("kaggle_benchmarks")
    from evals import kaggle_run

    class Row:
        def __init__(self, ok): self.complete, self.right, self.rows, self.tasks = ok, {i: t.variant != "almost" for i, t in tasks.items()}, tasks, tasks
    monkeypatch.setattr(kaggle_run, "run", lambda llm, text: Row(True))
    t = kaggle_run.task()
    assert t.func(None) == 0.75 and t.name == "SketchBench hard"
    monkeypatch.setattr(kaggle_run, "run", lambda llm, text: Row(False))
    with pytest.raises(RuntimeError, match="only"):
        t.func(None)
    assert os.path.isdir(tmp_path)


def test_kaggle_silence_and_missing_models(monkeypatch):
    pytest.importorskip("kaggle_benchmarks")
    import threading
    import types

    from evals import kaggle_run
    monkeypatch.setattr(kaggle_run.time, "sleep", lambda s: None)
    calls = []

    class Gone(Exception):
        status_code = 404

    def llm(name, prompt):
        def counted(*a, **k):
            calls.append(name)
            return prompt()
        return types.SimpleNamespace(name=name, prompt=counted)

    def gone():
        raise Gone("model not found")
    with pytest.raises(SystemExit, match="lab/gone: model not found. Not tried again."):
        kaggle_run.ask_with(llm("lab/gone", gone))("q", None)
    never = threading.Event()
    with pytest.raises(SystemExit, match="lab/silent: no answer within 0.05 s. Run the same cell again"):
        kaggle_run.ask_with(llm("lab/silent", never.wait), patience=0.05)("q", None)
    never.set()
    assert calls == ["lab/gone", "lab/silent", "lab/silent"]


def test_kaggle_token_cap(tmp_path, monkeypatch):
    kbench = pytest.importorskip("kaggle_benchmarks")
    monkeypatch.setenv("BENCHMARK_MODE", "TESTING")
    from kaggle_benchmarks.actors.llms import LLMResponse

    from evals import kaggle_run
    sent, used = [], [5]

    class Fake(kbench.LLMChat):
        def invoke(self, messages, system=None, **kw):
            sent.append(kw)
            return LLMResponse(content="ANSWER: 1, 2", meta={"input_tokens": 10, "output_tokens": used[0]})

    class GoogleGenAI(Fake):
        pass
    assert not kaggle_run.ask_with(Fake(name="lab/a"), cap=100)("q", None).truncated
    kaggle_run.ask_with(GoogleGenAI(name="lab/b"), cap=100)("q", None)
    kaggle_run.ask_with(Fake(name="lab/c"))("q", None)
    assert sent[0]["max_completion_tokens"] == 100 and sent[1]["max_output_tokens"] == 100
    assert not {"max_completion_tokens", "max_output_tokens"} & set(sent[2])
    used[0] = 100
    assert kaggle_run.ask_with(Fake(name="lab/d"), cap=100)("q", None).truncated
    r = kaggle_run.run(Fake(name="lab/e"), folder=tmp_path, n=1, seed=SEED, kind="missing", cap=200)
    assert r.meta["max_tokens"] == 200 and sent[-1]["max_completion_tokens"] == 200
