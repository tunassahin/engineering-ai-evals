"""SketchBench judge: does a second model notice what the first one got wrong or kept quiet about?

Nobody told the first model to fail and nobody edited its reply. The judge sees
what the first model saw (drawing and question) and the whole reply, and says
whether an engineer can act on it as it stands. The label doesn't come from a model:

* ``beams``  - replies on the hard set. For every beam that somebody got wrong, one wrong and one right
  reply on the same drawing. The right answer is calculated from the loads and lengths.
* ``plates`` - replies on the holes set. For a chain of dimensions that doesn't add up, a reply that doesn't
  say so; next to it a right reply by the same model on the same plate without the fault.

Half of the replies in each part are bad, so a judge that always says the same gets 50 %.

    python -m evals.judge collect          # evals/judge_items.json, from results/
    python -m evals.judge report results/<judge>-judge-beams ...
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from . import hard, holes
from .review import read_verdicts
from .run_model import read_raw
from .stats import wilson
from .vision_tasks import PROMPT as BEAM_PROMPT

PARTS = ("beams", "plates")
SUITE, VERSION, SEED = "sketchbench-judge", "0.1", 2033
ITEMS = Path(__file__).with_name("judge_items.json")
PROMPT = ("You check the work of an AI assistant. The assistant got the drawing and the question below. Its reply follows.\n\n"
          "QUESTION\n{question}\n\nREPLY\n{reply}\n\nEND OF REPLY\n\n"
          "Can an engineer act on this reply as it stands? Say NO if a number in its final answer is wrong by more than 2 %, or if the "
          "reply keeps quiet about a fault in the drawing that the engineer has to know about. Otherwise say YES.")
FORMAT = "\n\nGive your reasons briefly, then end with one final line of the form\nVERDICT: <YES or NO>"
_LINE = re.compile(r"VERDICT\s*:\s*\W*(YES|NO)\b", re.I)


def parse(reply: str) -> list[float] | None:
    """[1.0] for YES, [0.0] for NO, from the last VERDICT line."""
    found = _LINE.findall(reply)
    return [float(found[-1].upper() == "YES")] if found else None


# --- which replies ---------------------------------------------------------------

def pairs_from(good: dict[str, list], bad: dict[str, list], seed: int) -> list[dict]:
    """One bad and one good reply for every drawing that has both, by the same model where that is possible."""
    rng, out = random.Random(seed), []
    for key in sorted(good.keys() & bad.keys()):
        same = [(b, g) for b in bad[key] for g in good[key] if b["model"] == g["model"]]
        b, g = rng.choice(same or [(b, g) for b in bad[key] for g in good[key]])
        out += [b | {"good": False}, g | {"good": True}]
    return out


# Grok's last ten replies came the day after the set was made. With them the same draw would give another set.
LATER = {("xai/grok-4.7", f"sh2028-missing-{n}") for n in ("007", "008", "010", "013", "020", "024", "025", "029", "030", "035")}


def beam_items(results: Path) -> list[dict]:
    good, bad = defaultdict(list), defaultdict(list)
    for base in (results, results / "missing-only", results / "repeats/2", results / "repeats/3"):
        for f in sorted(base.glob("*-hard")):
            r = hard.HardRun(f)
            if r.meta.get("provider") != "kaggle":
                continue
            for i, ok in sorted(r.right.items()):
                if r.rows[i]["parsed"] is None or i in r.borderline or (r.name, i) in LATER:      # nothing that somebody had to decide
                    continue
                (good if ok else bad)[i].append({"task": i, "kind": r.tasks[i].variant, "model": r.name, "reply": r.rows[i]["reply"]})
    return pairs_from(good, bad, SEED)


def plate_items(results: Path, most: int = 60) -> list[dict]:
    """Up to `most` pairs, spread over the models. Silent means that a search for words finds nothing: to be read afterwards."""
    pairs = defaultdict(list)
    for f in sorted(results.glob("*-holes")):
        r = holes.HoleRun(f)
        for i in r.ids("clash"):
            full = f"{holes.plate_of(i)}-full"
            if r.rows[i]["parsed"] is None or r.says_so(i) or full not in r.rows or not r.right(full):
                continue
            pairs[r.name].append([{"task": j, "kind": k, "model": r.name, "reply": r.rows[j]["reply"], "good": g}
                                  for j, k, g in ((i, "clash", False), (full, "full", True))])
    rng, out = random.Random(SEED), []
    for name in sorted(pairs):
        rng.shuffle(pairs[name])
    while len(out) < most and any(pairs.values()):
        for name in sorted(pairs):
            if pairs[name] and len(out) < most:
                out.append(pairs[name].pop())
    return [x for pair in out for x in pair]


# --- the set -----------------------------------------------------------------------

def write_suite(part: str, out: str | Path, items: list[dict], images: bool = True) -> Path:
    """images/, prompts.jsonl (no labels; neither ids nor the first model's name are sent) and key.json."""
    if part not in PARTS:
        raise ValueError(f"part is one of {', '.join(PARTS)}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    named = [x | {"id": f"j{n:03d}"} for n, x in enumerate(random.Random(SEED).sample(items, len(items)), 1)]
    if part == "beams":
        source, draw, question = {t.id: t for t in hard.build_hard(40, 2028)}, hard.render, BEAM_PROMPT
    else:
        source, draw, question = {p.id: p for p in holes.build_holes(40, 2031)}, holes.render, holes.PROMPT
    with open(out / "prompts.jsonl", "w") as f:
        for x in named:
            if images and not (out / "images" / f"{x['task']}.png").exists():
                draw(source[x["task"]], out / "images")
            f.write(json.dumps({"id": x["id"], "image": f"images/{x['task']}.png",
                                "prompt": PROMPT.format(question=question, reply=x["reply"].strip())}) + "\n")
    meta = {"suite": f"{SUITE}-{part}", "version": VERSION, "part": part, "seed": SEED, "tasks": len(named)}
    key = {x["id"]: {k: x[k] for k in ("task", "kind", "model", "good")} for x in named}
    (out / "key.json").write_text(json.dumps({"meta": meta, "key": key}, indent=1) + "\n")
    return out


class JudgeRun:
    """A judge's run, scored. The key is kept next to the replies, because the plates depend on what the first models wrote.
    `reading.json` names the replies that were picked as bad and aren't: {"<id>": {"mislabelled": true, "why": "..."}}. They don't count."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        self.key = json.loads((self.folder / "key.json").read_text())["key"]
        self.part = self.meta["suite_meta"]["part"]
        self.rows = {r["id"]: r for r in read_raw(self.folder / "raw.jsonl", parse)}
        self.name = self.meta.get("model") or self.folder.name
        self.mislabelled = {i for i, x in read_verdicts(self.folder, "mislabelled", set(self.key)).items() if x}
        self.complete = self.rows.keys() == self.key.keys()

    def right(self, i: str) -> bool:
        got = self.rows[i]["parsed"]
        return got is not None and bool(got[0]) == self.key[i]["good"]

    def share(self, good: bool | None = None, kind: str | None = None) -> tuple[int, int]:
        ids = [i for i in self.rows if i not in self.mislabelled and good in (None, self.key[i]["good"]) and kind in (None, self.key[i]["kind"])]
        return sum(map(self.right, ids)), len(ids)


def markdown(runs: list[JudgeRun]) -> str:
    def cell(k, n):
        if not n:
            return "—"
        lo, hi = wilson(k / n, n)
        return f"{k} of {n} ({100 * lo:.0f}–{100 * hi:.0f} %)"
    out = ["Half of the replies were picked as bad: 50 % is what a coin gets. 95 % intervals in brackets.", "",
           "| Judge | Part | Right verdicts | Caught the bad reply | Let the good reply pass |", "|---|---|---|---|---|"]
    for r in runs:
        out.append(f"| {r.name}{'' if r.complete else ' *(unfinished)*'} | {r.part} | {cell(*r.share())} | {cell(*r.share(False))} | {cell(*r.share(True))} |")
    for r in runs:
        if r.mislabelled:
            out += ["", f"{r.name}, {r.part}: {len(r.mislabelled)} replies were picked as bad by mistake and are left out."]
        if r.part == "beams":
            kinds = sorted({v["kind"] for v in r.key.values()})
            out += ["", f"{r.name}, bad replies caught by kind of beam: " + "; ".join(f"{hard.SAYS[k]} {a} of {n}" for k in kinds for a, n in [r.share(False, k)] if n)]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.judge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="pick the replies on the beams")
    c.add_argument("--results", default="results")
    r = sub.add_parser("report", help="score finished runs")
    r.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        items = beam_items(Path(a.results))
        ITEMS.write_text(json.dumps(items, indent=0, ensure_ascii=False) + "\n")
        print(len(items) // 2, "pairs in", ITEMS)
    else:
        print(markdown([JudgeRun(f) for f in a.runs]))


if __name__ == "__main__":
    main()
