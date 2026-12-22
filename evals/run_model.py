"""Run a vision model on a SketchBench suite with your own API key.

The key is read from the environment and sent only to the provider; nothing
goes anywhere else. Answers are written after every task, so an interrupted
run resumes where it stopped.

    export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY
    python -m evals.run_model sketchbench-dev --provider anthropic \\
        --model claude-sonnet-5-5 --out results/claude-sonnet-5-5
    python -m evals.sketchbench grade sketchbench-dev/key.json \\
        results/claude-sonnet-5-5/answers.json

Every raw reply is kept in raw.jsonl next to answers.json, so any score can be
audited line by line. A reply without a final ``ANSWER: <R_B>, <M_max>`` line
is recorded as unanswered (and graded wrong) rather than guessed from the
text.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

FORMAT = ("\n\nShow your working briefly, then end with one final line of the form\n"
          "ANSWER: <reaction at B in kN>, <maximum bending moment in kN*m>")

_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_ANSWER = re.compile(rf"ANSWER\s*:\s*\**\s*({_NUM})\s*(?:kN)?\s*[,;]\s*({_NUM})",
                     re.IGNORECASE)

Ask = Callable[[str, bytes], str]   # (prompt, png bytes) -> reply text


def parse_answer(reply: str) -> list[float] | None:
    """The two numbers on the last ANSWER line, or None if there is none."""
    found = _ANSWER.findall(reply.replace("\u2212", "-"))
    if not found:
        return None
    return [float(x) for x in found[-1]]


# --- providers -------------------------------------------------------------------

def _post(url: str, headers: dict, body: dict, timeout: float = 120) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 headers | {"content-type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 529) and attempt < 4:
                time.sleep(2 ** attempt * 5)
                continue
            detail = e.read().decode(errors="replace")[:500]
            raise SystemExit(f"{url}: HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            # a dropped connection or a slow reply should not end a 300-task run
            if attempt < 4:
                time.sleep(2 ** attempt * 5)
                continue
            raise SystemExit(f"{url}: {e}. Run the same command again to resume.") from None
    raise SystemExit(f"{url}: giving up after retries")


def anthropic(model: str, max_tokens: int) -> Ask:
    key = os.environ.get("ANTHROPIC_API_KEY") or sys.exit("set ANTHROPIC_API_KEY")

    def ask(prompt: str, png: bytes) -> str:
        body = {"model": model, "max_tokens": max_tokens, "messages": [{
            "role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(png).decode()}},
                {"type": "text", "text": prompt}]}]}
        r = _post("https://api.anthropic.com/v1/messages",
                  {"x-api-key": key, "anthropic-version": "2023-06-01"}, body)
        return "".join(c.get("text", "") for c in r.get("content", []))
    return ask


def openai(model: str, max_tokens: int) -> Ask:
    key = os.environ.get("OPENAI_API_KEY") or sys.exit("set OPENAI_API_KEY")
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    def ask(prompt: str, png: bytes) -> str:
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        body = {"model": model, "max_completion_tokens": max_tokens, "messages": [{
            "role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": url}}]}]}
        r = _post(f"{base}/chat/completions", {"authorization": f"Bearer {key}"}, body)
        return r["choices"][0]["message"].get("content") or ""
    return ask


PROVIDERS = {"anthropic": anthropic, "openai": openai}


# --- run ---------------------------------------------------------------------------

def run(suite: str | Path, out: str | Path, ask: Ask, *, limit: int | None = None,
        meta: dict | None = None, pause: float = 0.0) -> dict:
    suite, out = Path(suite), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    answers_path, raw_path = out / "answers.json", out / "raw.jsonl"
    # raw.jsonl is the record; answers.json is derived from it. A run killed between the two
    # writes, or halfway through a line, must not lose or skip a task.
    answers, done, good = {}, set(), []
    for line in raw_path.read_text().splitlines() if raw_path.exists() else []:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        good.append(line)
        done.add(row["id"])
        if row["parsed"] is not None:
            answers[row["id"]] = row["parsed"]
    if good:
        raw_path.write_text("\n".join(good) + "\n")

    items = [json.loads(line) for line in (suite / "prompts.jsonl").read_text().splitlines()]
    todo = [it for it in items if it["id"] not in done][:limit]
    for i, it in enumerate(todo, 1):
        reply = ask(it["prompt"] + FORMAT, (suite / it["image"]).read_bytes())
        parsed = parse_answer(reply)
        with open(raw_path, "a") as f:
            f.write(json.dumps({"id": it["id"], "reply": reply, "parsed": parsed}) + "\n")
        if parsed is not None:
            answers[it["id"]] = parsed
        answers_path.write_text(json.dumps(answers, indent=1) + "\n")
        print(f"[{len(done) + i}/{len(items)}] {it['id']}: {parsed}", flush=True)
        if pause:
            time.sleep(pause)

    info = (meta or {}) | {"suite": str(suite), "finished": datetime.now(timezone.utc)
                           .strftime("%Y-%m-%dT%H:%M:%SZ"), "format": FORMAT.strip()}
    key_meta = suite / "key.json"
    if key_meta.exists():
        info["suite_meta"] = json.loads(key_meta.read_text())["meta"]
    (out / "meta.json").write_text(json.dumps(info, indent=1) + "\n")
    return answers


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.run_model", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", help="folder written by `sketchbench build`")
    ap.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", help="results folder (default results/<model>)")
    ap.add_argument("--limit", type=int, help="only this many tasks (try 3 first)")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--pause", type=float, default=0.0, help="seconds between calls")
    a = ap.parse_args(argv)
    ask = PROVIDERS[a.provider](a.model, a.max_tokens)
    out = a.out or f"results/{a.model}"
    answers = run(a.suite, out, ask, limit=a.limit, pause=a.pause,
                  meta={"provider": a.provider, "model": a.model,
                        "max_tokens": a.max_tokens})
    print(f"{len(answers)} answers in {out}/answers.json")


if __name__ == "__main__":
    main()
