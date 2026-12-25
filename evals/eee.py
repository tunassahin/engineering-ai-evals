"""Finished runs in the format of Every Eval Ever, the shared database of evaluation results.

    python -m evals.eee results/*/ --out eee
    cd eee && every_eval_ever validate 'data/*/*/*/*.json*'      # pip install every-eval-ever

Writes data/<suite>/<developer>/<model>/<uuid>.json with the scores, and next to
it <uuid>_samples.jsonl with every reply. Nothing is sent anywhere. The format and
the way to contribute: https://github.com/evaleval/every_eval_ever
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

from . import __version__, hard, report, sketchbench
from .run_model import FORMAT
from .stats import wilson
from .vision_tasks import PROMPT

SCHEMA = "0.3.0"
REPO = "https://github.com/tunassahin/engineering-ai-evals"
DEVELOPERS = {"gemini": "google", "gpt": "openai", "o1": "openai", "o3": "openai", "o4": "openai", "claude": "anthropic"}


def model_id(name: str) -> str:
    """developer/model, as the database wants it."""
    if "/" in name:
        return name
    dev = next((d for start, d in DEVELOPERS.items() if name.lower().startswith(start)), None)
    if dev is None:
        raise SystemExit(f"Who made {name}? Give it as --model-id developer/{name}")
    return f"{dev}/{name}"


def _run(folder: Path):
    """The scored run, its name in the database, and (id, title, tasks, share, low, high) for every score."""
    m = json.loads((folder / "meta.json").read_text())["suite_meta"]
    if m["suite"] in hard.SUITES:
        r = hard.HardRun(folder)
        ids = {None: list(r.tasks)} | {k: [i for i, t in r.tasks.items() if t.variant == k] for k in hard.KINDS}
        parts = []
        for k, tasks in ids.items():
            p = sum(r.right.get(i, False) for i in tasks) / len(tasks)
            parts.append((k or "all", f"{m['suite']}: {hard.SAYS[k] if k else 'all four kinds'}", tasks, p, *wilson(p, len(tasks))))
        return r, m["suite"], parts
    with tempfile.TemporaryDirectory() as d:
        r = report.Run(folder, sketchbench.write_suite(m["n"], m["seed"], d, render_images=False))
    s = r.summary() if r.complete else None
    parts = [(v, f"sketchbench: {v}", [i for i, t in r.tasks.items() if v == "overall" or t.variant == v], *(s[v] if s else (0, 0, 1)))
             for v in ("overall", *sketchbench.VARIANTS)]
    return r, "sketchbench", parts


def convert(folder: str | Path, out: str | Path, as_model: str | None = None) -> Path:
    folder = Path(folder)
    r, suite, parts = _run(folder)
    if not r.complete:
        raise SystemExit(f"{folder} is not finished: {len(r.rows)} of {len(r.tasks)} tasks.")
    if unread := sorted(r.borderline - r.reviews.keys()):
        raise SystemExit(f"{folder}: read these answers first, see evals/review.py: {', '.join(unread)}")
    model, m = as_model or model_id(r.name), r.meta["suite_meta"]
    stamp = str(int(datetime.fromisoformat(r.meta["finished"].replace("Z", "+00:00")).timestamp()))
    eid = f"{suite}/{model}/{stamp}"
    uid = uuid.UUID(bytes=hashlib.sha256(eid.encode()).digest()[:16], version=4)      # the same run always gets the same name
    place = Path("data") / suite / re.sub(r"[^\w./-]", "_", model)
    closed = model.split("/")[0] in ("google", "openai", "anthropic") and not re.search("gemma|gpt-oss", model)

    def rid(k): return f"{eid}#{k}"
    kind_of = {i: k for k, _, tasks, *_ in parts[1:] for i in tasks}
    title = {k: t for k, t, *_ in parts}
    words = suite == hard.SUITES[1]
    lines = []
    for i, row in r.rows.items():
        t, got = r.tasks[i], row["parsed"]
        ref = ", ".join(f"{a:.4f}".rstrip("0").rstrip(".") for a in t.answers)
        asked = (f"{hard.TEXT_PROMPT}\n\n{hard.describe(t)}" if words else PROMPT) + FORMAT
        lines.append(json.dumps({
            "schema_version": SCHEMA, "evaluation_id": eid, "model_id": model, "evaluation_name": title[kind_of[i]],
            "evaluation_result_id": rid(kind_of[i]), "sample_id": i,
            "sample_hash": hashlib.sha256((asked + ref).encode()).hexdigest(),
            "interaction_type": "single_turn",
            "input": {"raw": asked, "reference": [ref]}, "output": {"raw": [row["reply"]]},
            "answer_attribution": [{"turn_idx": 0, "source": "output.raw", "extraction_method": "regex", "is_terminal": True,
                                    "extracted_value": ", ".join(f"{g:g}" for g in got) if got else ""}],
            "evaluation": {"score": float(r.right[i]), "is_correct": bool(r.right[i])},
            "token_usage": {"input_tokens": row["tokens_in"], "output_tokens": row["tokens_out"], "total_tokens": row["tokens_in"] + row["tokens_out"]},
            "metadata": {"kind": t.variant} | ({} if words else {"image": f"{i}.png, drawn by the generator"})
                        | ({"read_again": r.reviews[i]["why"]} if i in r.reviews else {})}, ensure_ascii=False))
    folder_out = Path(out) / place
    folder_out.mkdir(parents=True, exist_ok=True)
    samples = "\n".join(lines) + "\n"
    (folder_out / f"{uid}_samples.jsonl").write_text(samples, encoding="utf-8")

    build = f"python -m evals.{'sketchbench' if suite == 'sketchbench' else 'hard'} build --n {m['n']} --seed {m['seed']}{' --text' if words else ' --marked' if suite == hard.SUITES[2] else ''}"
    args = {"max_tokens": r.meta["max_tokens"]} if r.meta.get("max_tokens") else {}
    results = [{
        "evaluation_result_id": rid(k), "evaluation_name": name,
        "source_data": {"dataset_name": f"{suite} v{m['version']}", "source_type": "url", "url": [REPO],
                        "additional_details": {"rebuild_with": build, "suite_sha256": r.meta["suite_sha256"]}},
        "metric_config": {"evaluation_description": "Simply supported beam with point loads: reaction at B and largest bending moment, "
                          "both within 2 %; accepted answers more than 0.5 % off are read again, one by one",
                          "metric_id": "accuracy", "metric_name": "Accuracy", "metric_kind": "accuracy", "metric_unit": "proportion",
                          "lower_is_better": False, "score_type": "continuous", "min_score": 0, "max_score": 1},
        "score_details": {"score": p, "uncertainty": {"num_samples": len(tasks), "confidence_interval":
                          {"lower": lo, "upper": hi, "confidence_level": 0.95,
                           "method": "Wilson, effective number of beams" if (suite, k) == ("sketchbench", "overall") else "Wilson"}}},
        "generation_config": {"generation_args": args, "additional_details": {"sampling": "the provider's default settings", "runs_per_task": "1"}},
    } for k, name, tasks, p, lo, hi in parts]
    log = {
        "schema_version": SCHEMA, "evaluation_id": eid, "evaluation_timestamp": r.meta["finished"], "retrieved_timestamp": stamp,
        "source_metadata": {"source_name": "engineering-ai-evals", "source_type": "evaluation_run", "source_organization_name": "Tuna Şahin",
                            "source_organization_url": "https://tunasahin.com", "evaluator_relationship": "third_party"},
        "eval_library": {"name": "engineering-ai-evals", "version": __version__},
        "model_info": {"name": r.name, "id": model, "developer": model.split("/")[0], "inference_platform": r.meta.get("provider") or "unknown",
                       "additional_details": {"deployment_type": "externally_managed", "model_availability": "closed_weights" if closed else "unknown"}},
        "evaluation_results": results,
        "detailed_evaluation_results": {"format": "jsonl", "file_path": (place / f"{uid}_samples.jsonl").as_posix(), "hash_algorithm": "sha256",
                                        "checksum": hashlib.sha256(samples.encode()).hexdigest(), "total_rows": len(lines)}}
    path = folder_out / f"{uid}.json"
    path.write_text(json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.eee", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="eee")
    ap.add_argument("--model-id", help="developer/model, if it can't be told from the name (one run at a time)")
    a = ap.parse_args(argv)
    if a.model_id and len(a.runs) > 1:
        ap.error("--model-id goes with one run")
    for f in a.runs:
        print(convert(f, a.out, a.model_id))


if __name__ == "__main__":
    main()
