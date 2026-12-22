"""The whole path, over real HTTP: a small server on this computer speaks the providers'
formats and plays models whose behaviour is known, so every number in the report can be checked."""

import base64
import hashlib
import json
import math
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from evals import bench, report, run_model, sketchbench, stats

N, SEED = 12, 77


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    return sketchbench.write_suite(N, SEED, tmp_path_factory.mktemp("bench") / "suite")


class Server:
    """Answers from the task's true numbers, changed by `behave(task, truth)`."""

    def __init__(self, suite):
        self.tasks = {t.id: t for t in sketchbench.build_suite(N, SEED)}
        self.by_png = {hashlib.sha256((suite / "images" / f"{i}.png").read_bytes()).hexdigest(): t
                       for i, t in self.tasks.items()}
        self.behave = lambda t, truth: truth
        self.requests, self.fail_first, self.thinking = [], 0, 300
        lock, outer = threading.Lock(), self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def send(self, code, body, **headers):
                data = json.dumps(body).encode()
                self.send_response(code)
                for k, v in ({"content-length": len(data)} | headers).items():
                    self.send_header(k.replace("_", "-"), str(v))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                with lock:
                    outer.requests.append((self.path, dict(self.headers), body))
                    fail = outer.fail_first > 0
                    outer.fail_first -= fail
                if fail:
                    return self.send(429, {"error": "slow down"}, retry_after=0)
                parts = body["messages"][0]["content"]
                claude = self.path.endswith("/messages")
                if claude:
                    img = next(p for p in parts if p["type"] == "image")["source"]["data"]
                    cap = body["max_tokens"]
                else:
                    img = next(p for p in parts if p["type"] == "image_url")["image_url"]["url"].split(",")[1]
                    cap = body["max_completion_tokens"]
                t = outer.by_png[hashlib.sha256(base64.b64decode(img)).hexdigest()]
                a = outer.behave(t, list(t.answers))
                text = a if isinstance(a, str) else f"Working ...\nANSWER: {a[0]:.3f}, {a[1]:.3f}"
                used = outer.thinking + 50
                cut = used > cap
                if cut:                          # all of it went into thinking
                    text, used = "", cap
                if claude:
                    content = [{"type": "thinking", "thinking": "ANSWER: 1, 1"}] + ([] if cut else [{"type": "text", "text": text}])
                    return self.send(200, {"model": body["model"] + "-0", "content": content,
                                           "stop_reason": "max_tokens" if cut else "end_turn",
                                           "usage": {"input_tokens": 1000, "output_tokens": used}})
                self.send(200, {"model": body["model"], "choices": [{"message": {"content": text or None},
                                                                    "finish_reason": "length" if cut else "stop"}],
                                "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1000 + used}})

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"


@pytest.fixture
def server(suite, monkeypatch):
    s = Server(suite)
    for p in run_model.PROVIDERS:
        monkeypatch.setenv(f"{p.upper()}_BASE_URL", s.url)
        monkeypatch.setenv(run_model.KEYS[p], "secret-key")
    monkeypatch.setattr(run_model.time, "sleep", lambda x: None)
    yield s
    s.http.shutdown()


def go(suite, out, provider="anthropic", *extra):
    run_model.main([str(suite), "--provider", provider, "--model", "m1", "--out", str(out), "--price", "2,10", *extra])
    return report.Run(out, suite)


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_a_perfect_model_scores_100_through_every_provider(suite, server, tmp_path, provider):
    server.fail_first = 3                                                  # rate limits are waited out
    r = go(suite, tmp_path, provider)
    assert r.complete and all(r.right.values()) and r.errors() == {}
    assert len(server.requests) == 3 * N + 3
    path, headers, _ = server.requests[-1]
    assert path == ("/v1/messages" if provider == "anthropic" else "/v1/chat/completions")
    assert any("secret-key" in v for k, v in headers.items() if k.lower() in ("x-api-key", "authorization"))
    # thinking is billed, also where the endpoint leaves it out of completion_tokens
    assert r.meta["cost_usd"] == pytest.approx(3 * N * (1000 * 2 + 350 * 10) / 1e6)
    for f in tmp_path.iterdir():
        assert "secret-key" not in f.read_text()


def test_replies_cut_off_by_the_limit_are_not_wrong_answers(suite, server, tmp_path):
    """With 2048 tokens and a model that thinks for 3000, the old runner scored 0 %."""
    server.thinking = 3000
    r = go(suite, tmp_path, "anthropic", "--max-tokens", "2048")
    assert r.errors() == {"cut off": 3 * N}
    with pytest.raises(SystemExit, match="real provider|cut off"):
        report.write([r], tmp_path)
    go(suite, tmp_path, "anthropic", "--max-tokens", "2048")               # same limit: nothing to gain, nothing asked
    assert len(server.requests) == 3 * N
    r = go(suite, tmp_path, "anthropic", "--max-tokens", "16000")          # more room: asked again
    assert len(server.requests) == 6 * N and all(r.right.values())
    assert r.meta["tokens_out"] == 3 * N * (2048 + 3050)                   # both rounds were paid for


def test_errors_are_told_apart(suite, server, tmp_path):
    tasks = server.tasks

    def behave(t, truth):
        k = int(t.id.split("-")[1])
        if t.variant == "perturbed":
            return list(tasks[t.id[:-2]].answers)                          # never looks at the change
        if t.variant == "distractor":
            return truth
        return {1: "I can't tell.", 2: [t.reaction_a, truth[1]], 3: [truth[0], 2 * truth[1]],
                4: [3 * truth[0], truth[1]], 5: [0.0, 0.0]}.get(k, truth)
    server.behave = behave
    r = go(suite, tmp_path)
    e = r.errors()
    assert e.pop("twin") == N and e.pop("no answer") == 1 and e.pop("moment only") == 1 and e.pop("both") == 1
    assert sum(e.values()) == 2 and e["reaction only"] >= 1                # 2 is a swap unless both reactions are equal
    s = r.summary()
    assert s["original"][0] == pytest.approx((N - 5) / N) and s["perturbed"][0] == 0 and s["distractor"][0] == 1
    assert s["gap"][0] == pytest.approx((N - 5) / N) and s["gap"][1] > 0
    assert s["drop"][0] == pytest.approx(-5 / N)


def test_the_run_stops_at_the_cost_limit_and_resumes(suite, server, tmp_path):
    one = (1000 * 2 + 350 * 10) / 1e6
    go(suite, tmp_path, "openai", "--max-cost", str(10 * one), "--workers", "1")
    assert len(server.requests) == 10
    r = go(suite, tmp_path, "openai")
    assert len(server.requests) == 3 * N and r.complete
    with pytest.raises(ValueError):
        run_model.run(suite, tmp_path / "x", lambda *a: "", max_cost=1)


def test_one_folder_holds_one_model_and_one_suite(suite, server, tmp_path):
    go(suite, tmp_path, "openai", "--limit", "2")
    with pytest.raises(SystemExit, match="another --out"):
        run_model.main([str(suite), "--provider", "openai", "--model", "m2", "--out", str(tmp_path)])
    other = sketchbench.write_suite(2, 1, tmp_path / "other")
    with pytest.raises(SystemExit, match="another --out"):
        go(other, tmp_path, "openai")


def test_bench_asks_before_spending_and_hides_the_key(suite, server, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(bench.getpass, "getpass", lambda prompt: "typed-key")
    args = ["--provider", "openai", "--model", "m1", "--price", "2,10", "--suite", str(suite), "--out", str(tmp_path / "r")]
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    bench.main(args)
    assert len(server.requests) == 5                                       # the trial, and no more without a yes
    assert "The other 31 tasks: about $0.17" in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    bench.main(args)
    text = capsys.readouterr().out
    assert len(server.requests) == 3 * N and "| m1 | 100 % (76–100)" in text
    assert "typed-key" not in text


def test_only_finished_runs_of_real_providers_are_published(suite, server, tmp_path):
    r = go(suite, tmp_path / "r", "openai")
    (tmp_path / "README.md").write_text(f"top\n{report.BEGIN}\nold\n{report.END}\nbottom\n")
    with pytest.raises(SystemExit, match="real provider"):
        report.write([r], tmp_path)
    assert "old" in (tmp_path / "README.md").read_text() and not (tmp_path / "RESULTS.md").exists()
    r.local = False
    report.write([r], tmp_path)
    s = (tmp_path / "README.md").read_text()
    assert s.startswith("top\n") and s.endswith("bottom\n") and "old" not in s and "| m1 | 100 %" in s
    assert (tmp_path / "docs" / "results.png").read_bytes()[:4] == b"\x89PNG"


# --- statistics --------------------------------------------------------------------

def test_wilson_solves_the_score_equation():
    for x, n in ((0, 10), (3, 17), (50, 100), (100, 100)):
        for q in stats.wilson(x / n, n):
            if 1e-12 < q < 1 - 1e-12:
                assert abs(x / n - q) == pytest.approx(stats.Z * math.sqrt(q * (1 - q) / n))
    assert stats.wilson(1, 100)[0] == pytest.approx(0.963, abs=1e-3)       # 100 of 100 is not "exactly 100 %"


def test_intervals_always_contain_the_estimate():
    for n in range(1, 60):
        for x in range(n + 1):
            lo, hi = stats.wilson(x / n, n)
            assert 0 <= lo <= x / n <= hi <= 1
            a, b = [i < x for i in range(n)], [i % 2 == 0 for i in range(n)]
            for pair in ((a, b), (a, a), (a, [True] * n), ([False] * n, a)):
                d, lo, hi = stats.paired_difference(*pair)
                assert -1 <= lo <= d <= hi <= 1


def test_intervals_cover_the_truth_about_as_often_as_they_say():
    rng = random.Random(4)
    n, rounds = 100, 1500
    for hard, slip in ((0.1, 0.02), (0.5, 0.15), (0.02, 0.3)):             # a beam may be hard; a change costs a slip
        truth_gap = (1 - hard) * slip
        truth_all = (1 - hard) * (3 - slip) / 3
        hit_gap = hit_all = 0
        for _ in range(rounds):
            groups = []
            for _ in range(n):
                ok = rng.random() >= hard
                groups.append((ok, ok and rng.random() >= slip, ok))
            _, lo, hi = stats.paired_difference([g[0] for g in groups], [g[1] for g in groups])
            hit_gap += lo <= truth_gap <= hi
            _, lo, hi = stats.grouped_share(groups)
            hit_all += lo <= truth_all <= hi
        assert 0.93 < hit_gap / rounds and 0.93 < hit_all / rounds < 0.98, (hard, slip, hit_gap, hit_all)


def test_sign_test_against_counting_every_outcome():
    for up, down in ((0, 0), (5, 0), (3, 7), (6, 6), (1, 11)):
        n = up + down
        far = sum(abs(bin(k).count("1") - n / 2) >= abs(up - n / 2) for k in range(2 ** n)) / 2 ** n
        assert stats.sign_test([1] * up + [-1] * down + [0] * 4) == pytest.approx(far)


def test_two_models_side_by_side(suite, server, tmp_path):
    good = go(suite, tmp_path / "good", "openai")
    server.behave = lambda t, truth: [0, 0] if t.id != f"sb{SEED}-0001" else truth
    bad = go(suite, tmp_path / "bad", "openai")
    good.name, bad.name = "good", "bad"
    text = report.markdown([bad, good])
    assert text.index("| good |") < text.index("| bad |")                  # best first
    assert f"- good vs bad: better on {N} beams, worse on 0, p < 0.001\n" in text
    assert "p = 1.000 (no clear difference)" in report.markdown([good, good])
    report.figure([bad, good], tmp_path / "f.png")


def test_requests_are_spaced_out_on_request(suite, server, tmp_path):
    import time
    t0 = time.monotonic()
    go(suite, tmp_path, "gemini", "--limit", "7", "--rpm", "600")
    assert len(server.requests) == 7 and time.monotonic() - t0 >= 0.6       # six gaps of 0.1 s


def test_a_used_up_quota_ends_the_run_and_it_resumes(suite, server, tmp_path):
    go(suite, tmp_path, "gemini", "--limit", "4")
    server.fail_first = 10 ** 6
    with pytest.raises(SystemExit, match="429.*again later"):
        go(suite, tmp_path, "gemini")
    server.fail_first, before = 0, len(server.requests)
    r = go(suite, tmp_path, "gemini")
    assert r.complete and len(server.requests) - before == 3 * N - 4


def test_bench_on_a_free_tier(suite, server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    bench.main(["--provider", "gemini", "--model", "m1", "--price", "0,0", "--rpm", "6000", "--suite", str(suite),
                "--out", str(tmp_path / "r")])
    assert len(server.requests) == 3 * N and "about $0.00" in capsys.readouterr().out
