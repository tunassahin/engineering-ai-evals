"""Run a vision model on a SketchBench suite with your own API key.

The key is read from the environment and sent only to the provider; nothing
goes anywhere else. Answers are written after every task, so an interrupted
run resumes where it stopped.

    export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY, GEMINI_API_KEY
    python -m evals.run_model sketchbench-dev --provider anthropic \\
        --model claude-sonnet-5-5 --price 2,10 --max-cost 5
    python -m evals.report sketchbench-dev results/*/

(``python -m evals.bench`` does all of this in one go, with a small trial first.)

Every raw reply is kept in raw.jsonl next to answers.json, so any score can be
audited line by line. A reply without a final ``ANSWER: <R_B>, <M_max>`` line
is recorded as unanswered (and graded wrong) rather than guessed from the
text. So is one that says something more after that line. A reply cut off by the token limit is not an answer at all: it is
marked as truncated, and asked again when the run is repeated with a higher
``--max-tokens``. Models that think before they answer spend those tokens on
thinking too, so a low limit would measure the limit, not the model.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

FORMAT = ("\n\nShow your working briefly, then end with one final line of the form\n"
          "ANSWER: <reaction at B in kN>, <maximum bending moment in kN*m>")

_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_S = r"[^\S\n]*"          # spaces, but the answer stays on one line
_MORE = _S + r"(?:…|\.{3})?"      # "25.333…" is a number that goes on, not something else
# Nothing but the two numbers and their units may stand on the line. "11,5; 22,75" is unanswered, not 11 and 5.
_ANSWER = re.compile(rf"ANSWER{_S}:{_S}\**{_S}({_NUM}){_MORE}{_S}(?:kN)?{_S}[,;]{_S}({_NUM}){_MORE}{_S}(?:kN{_S}[*·⋅.-]?{_S}m)?[\s.*$`~]*\Z",
                     re.IGNORECASE)

def last_answer(text: str) -> int | None:
    """Where the last "ANSWER:" stands, or None if a word stands right before it, as in "WRONG ANSWER: 6, 12".
    A finished sentence before it is fine."""
    at = [m.start() for m in re.finditer(r"ANSWER\s*:", text, re.IGNORECASE)]
    if not at or text[text.rfind("\n", 0, at[-1]) + 1:at[-1]].rstrip(" \t\r>*#$_`~")[-1:].isalnum():
        return None
    return at[-1]


def parse_answer(reply: str) -> list[float] | None:
    """The two numbers on the last ANSWER line, or None if it is missing, says anything else or isn't the end of the reply."""
    text = reply.replace("\u2212", "-")
    at = last_answer(text)
    found = None if at is None else _ANSWER.match(text, at)
    return [float(x) for x in found.groups()] if found else None


def picture_type(data: bytes) -> str:
    """What the first bytes say. A picture sent under the wrong name is refused."""
    return "jpeg" if data[:3] == b"\xff\xd8\xff" else "png"


# --- providers -------------------------------------------------------------------

@dataclasses.dataclass
class Reply:
    text: str
    truncated: bool = False      # stopped by the token limit
    stop: str = ""               # the provider's own reason
    model: str = ""              # the model that says it answered
    tokens_in: int = 0
    tokens_out: int = 0          # thinking included: it is billed as output


Ask = Callable[[str, "bytes | None"], "Reply | str"]   # (prompt, PNG or JPEG bytes, None for a task in words) -> reply


def _post(url: str, headers: dict, body: dict, timeout: float = 600) -> dict:
    # the timeout is long on purpose: giving up on a model that is still thinking
    # and asking again pays for the same task twice
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 headers | {"content-type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (408, 429, 500, 502, 503, 504, 529) and attempt < 4:
                try:
                    wait = float(e.headers.get("retry-after"))
                except (TypeError, ValueError):
                    wait = 2 ** attempt * 5
                time.sleep(min(wait, 120))
                continue
            detail = e.read().decode(errors="replace")[:500]
            hint = " Quota used up? Run the same command again later to resume." if e.code == 429 else ""
            raise SystemExit(f"{url}: HTTP {e.code}: {detail}{hint}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            # a dropped connection or a slow reply should not end a 300-task run
            if attempt < 4:
                time.sleep(2 ** attempt * 5)
                continue
            raise SystemExit(f"{url}: {e}. Run the same command again to resume.") from None
    raise SystemExit(f"{url}: giving up after retries")


def anthropic(model: str, max_tokens: int) -> Ask:
    key = os.environ.get("ANTHROPIC_API_KEY") or sys.exit("set ANTHROPIC_API_KEY")
    base = base_url("anthropic")

    def ask(prompt: str, png: bytes | None) -> Reply:
        figure = [{"type": "image", "source": {"type": "base64", "media_type": f"image/{picture_type(png)}",
                                               "data": base64.b64encode(png).decode()}}] if png else []
        body = {"model": model, "max_tokens": max_tokens, "messages": [{
            "role": "user", "content": [*figure, {"type": "text", "text": prompt}]}]}
        r = _post(f"{base}/messages", {"x-api-key": key, "anthropic-version": "2023-06-01"}, body)
        u, stop = r.get("usage", {}), r.get("stop_reason") or ""
        return Reply("".join(c.get("text", "") for c in r.get("content", [])
                             if c.get("type") == "text"),
                     stop == "max_tokens", stop, r.get("model", ""),
                     u.get("input_tokens", 0), u.get("output_tokens", 0))
    return ask


def _chat(provider: str, key_name: str) -> Callable[[str, int], Ask]:
    """Chat Completions, as spoken by OpenAI and by Google's compatible endpoint."""
    def make(model: str, max_tokens: int) -> Ask:
        key = os.environ.get(key_name) or sys.exit(f"set {key_name}")
        base = base_url(provider)

        def ask(prompt: str, png: bytes | None) -> Reply:
            figure = [{"type": "image_url", "image_url": {
                "url": f"data:image/{picture_type(png)};base64," + base64.b64encode(png).decode()}}] if png else []
            body = {"model": model, "max_completion_tokens": max_tokens, "messages": [{
                "role": "user", "content": [{"type": "text", "text": prompt}, *figure]}]}
            r = _post(f"{base}/chat/completions", {"authorization": f"Bearer {key}"}, body)
            choice, u = r["choices"][0], r.get("usage") or {}
            stop, tin = choice.get("finish_reason") or "", u.get("prompt_tokens", 0)
            # some endpoints leave thinking out of completion_tokens but not out of the total
            tout = max(u.get("completion_tokens", 0), u.get("total_tokens", 0) - tin)
            return Reply(choice["message"].get("content") or "", stop == "length", stop,
                         r.get("model", ""), tin, tout)
        return ask
    return make


PROVIDERS = {"anthropic": anthropic, "openai": _chat("openai", "OPENAI_API_KEY"),
             "gemini": _chat("gemini", "GEMINI_API_KEY")}
KEYS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}
_BASES = {"anthropic": "https://api.anthropic.com/v1", "openai": "https://api.openai.com/v1",
          "gemini": "https://generativelanguage.googleapis.com/v1beta/openai"}


def base_url(provider: str) -> str:
    """The provider's address, or the one in e.g. OPENAI_BASE_URL."""
    return os.environ.get(f"{provider.upper()}_BASE_URL", _BASES[provider]).rstrip("/")


# --- run ---------------------------------------------------------------------------

def cost(rows, price: tuple[float, float] | None) -> float | None:
    """US dollars for some records, from a price in dollars per million tokens (in, out)."""
    if price is None:
        return None
    return sum(r.get("tokens_in", 0) * price[0] + r.get("tokens_out", 0) * price[1]
               for r in rows) / 1e6


def read_raw(path: Path, parse: Callable[[str], "list[float] | None"] = parse_answer) -> list[dict]:
    """Every complete record; a line that was cut off when a run was killed is left out.
    The numbers are read from the reply again, so that a correction in `parse_answer` reaches runs made before it."""
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "reply" in row and not row.get("truncated"):
            row["parsed"] = parse(row["reply"])
        rows.append(row)
    return rows


def _fingerprint(suite: Path) -> str:
    return hashlib.sha256((suite / "prompts.jsonl").read_bytes()
                          + (suite / "key.json").read_bytes()).hexdigest()[:16]


def run(suite: str | Path, out: str | Path, ask: Ask, *, limit: int | None = None,
        meta: dict | None = None, pause: float = 0.0, workers: int = 1,
        max_tokens: int | None = None, price: tuple[float, float] | None = None,
        max_cost: float | None = None, rpm: float | None = None, only: set[str] | None = None,
        fmt: str = FORMAT, parse: Callable[[str], "list[float] | None"] = parse_answer) -> dict:
    """`only`: ask just these tasks now. The rest stays open for a later run into the same folder.
    `fmt` and `parse`: how the answer line has to look and how it is read, for a set that asks for something else than two numbers."""
    if max_cost is not None and price is None:
        raise ValueError("a cost limit needs the price per million tokens")
    suite, out = Path(suite), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    answers_path, raw_path, meta_path = out / "answers.json", out / "raw.jsonl", out / "meta.json"
    info = (meta or {}) | {"suite": str(suite), "suite_sha256": _fingerprint(suite),
                           "format": fmt.strip(), "max_tokens": max_tokens,
                           "price_usd_per_mtok": list(price) if price else None,
                           "suite_meta": json.loads((suite / "key.json").read_text())["meta"]}
    if meta_path.exists() and raw_path.exists():
        # two models or two suites in one folder would give a score that belongs to neither
        old = json.loads(meta_path.read_text())
        for k in ("provider", "model", "base_url", "suite_sha256", "format"):
            if k in old and old[k] != info.get(k):
                raise SystemExit(f"{out} holds a run with {k} = {old[k]!r}, not {info.get(k)!r}. "
                                 "Use another --out folder.")

    # raw.jsonl is the record; answers.json is derived from it. A run killed between the two
    # writes, or halfway through a line, must not lose or skip a task.
    rows = read_raw(raw_path, parse)
    if rows:
        raw_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    latest = {r["id"]: r for r in rows}

    def settled(r):                                # a truncated reply can be asked again with more room
        return not r.get("truncated") or (max_tokens or 0) <= (r.get("max_tokens") or 0)

    def save():
        info["finished"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        info["tokens_in"] = sum(r.get("tokens_in", 0) for r in rows)
        info["tokens_out"] = sum(r.get("tokens_out", 0) for r in rows)
        info["cost_usd"] = None if price is None else round(cost(rows, price), 4)
        info["served_by"] = sorted({r["model"] for r in rows if r.get("model")})
        answers = {i: r["parsed"] for i, r in latest.items() if r["parsed"] is not None}
        answers_path.write_text(json.dumps(answers, indent=1) + "\n")
        meta_path.write_text(json.dumps(info, indent=1) + "\n")
        return answers

    items = [json.loads(line) for line in (suite / "prompts.jsonl").read_text().splitlines()]
    done = {i for i, r in latest.items() if settled(r)}
    todo = [it for it in items if it["id"] not in done and (only is None or it["id"] in only)][:limit]
    lock, stop = threading.Lock(), threading.Event()
    pace, slot = threading.Lock(), [0.0]             # when the next request may leave
    save()

    def one(it):
        if rpm:
            with pace:
                wait = slot[0] - time.monotonic()
                slot[0] = max(slot[0], time.monotonic()) + 60 / rpm
            if wait > 0:
                stop.wait(wait)
        if stop.is_set():
            return
        t0 = time.monotonic()
        reply = ask(it["prompt"] + fmt, (suite / it["image"]).read_bytes() if it.get("image") else None)
        if isinstance(reply, str):
            reply = Reply(reply)
        parsed = None if reply.truncated else parse(reply.text)
        row = {"id": it["id"], "reply": reply.text, "parsed": parsed, "truncated": reply.truncated,
               "stop": reply.stop, "model": reply.model, "tokens_in": reply.tokens_in,
               "tokens_out": reply.tokens_out, "seconds": round(time.monotonic() - t0, 1),
               "max_tokens": max_tokens}
        with lock:
            with open(raw_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            rows.append(row)
            latest[it["id"]] = row
            done.add(it["id"])
            save()
            spent = cost(rows, price)
            print(f"[{len(done)}/{len(items)}] {it['id']}: "
                  f"{'cut off by the token limit' if reply.truncated else parsed}"
                  + ("" if spent is None else f"   ${spent:.2f}"), flush=True)
            if max_cost is not None and spent >= max_cost and not stop.is_set():
                stop.set()
                print(f"Stopped: ${spent:.2f} spent, the limit is ${max_cost:.2f}. "
                      "Run again with a higher --max-cost to go on.", flush=True)
        if pause:
            time.sleep(pause)

    with ThreadPoolExecutor(max(1, workers)) as pool:
        jobs = [pool.submit(one, it) for it in todo]
        try:
            for job in as_completed(jobs):
                job.result()
        except BaseException:                      # an API error or Ctrl-C: finish what is in flight, no more
            stop.set()
            raise
    return save()


def price_arg(text: str) -> tuple[float, float]:
    try:
        a, b = (float(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("give input,output in dollars per million tokens, e.g. 2,10") from None
    if a < 0 or b < 0:
        raise argparse.ArgumentTypeError("prices can't be negative")
    return a, b


def positive(text: str) -> float:
    x = float(text)
    if not x > 0:
        raise argparse.ArgumentTypeError("must be more than 0")
    return x


def add_options(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", help="results folder (default results/<model>)")
    ap.add_argument("--max-tokens", type=int, default=16000,
                    help="limit per reply, thinking included (default 16000)")
    ap.add_argument("--price", type=price_arg, metavar="IN,OUT",
                    help="dollars per million input and output tokens, from the provider's price page")
    ap.add_argument("--max-cost", type=float, help="stop once this many dollars are spent (needs --price)")
    ap.add_argument("--workers", type=int, default=4, help="requests at the same time (default 4)")
    ap.add_argument("--rpm", type=positive, help="at most this many requests per minute (free tiers have a limit)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.run_model", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", help="folder written by `sketchbench build`")
    add_options(ap)
    ap.add_argument("--limit", type=int, help="only this many tasks (try 3 first)")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds between calls")
    a = ap.parse_args(argv)
    if a.max_cost is not None and a.price is None:
        ap.error("--max-cost needs --price")
    out = a.out or f"results/{a.model.replace('/', '_')}"
    answers = run(a.suite, out, PROVIDERS[a.provider](a.model, a.max_tokens), limit=a.limit,
                  pause=a.pause, workers=a.workers, max_tokens=a.max_tokens, price=a.price,
                  max_cost=a.max_cost, rpm=a.rpm,
                  meta={"provider": a.provider, "model": a.model, "base_url": base_url(a.provider)})
    print(f"{len(answers)} answers in {out}/answers.json")


if __name__ == "__main__":
    main()
