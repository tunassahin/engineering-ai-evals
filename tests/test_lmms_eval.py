"""The scorer in integrations/lmms_eval has to agree with the one here on every stored reply."""
import importlib.util
import json
from pathlib import Path

import pytest

from evals.run_model import FORMAT, parse_answer
from evals.sketchbench import _ok

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("sketchbench_utils", ROOT / "integrations/lmms_eval/sketchbench/utils.py")
utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils)
KEY = json.loads((ROOT / "sketchbench-hard/key.json").read_text())["key"]
RAW = sorted(p for p in (ROOT / "results").rglob("raw.jsonl") if "-hard" in p.parent.name)


def test_same_prompt():
    assert utils.FORMAT == FORMAT


@pytest.mark.parametrize("path", RAW, ids=lambda p: str(p.parent.relative_to(ROOT / "results")))
def test_same_verdict(path):
    for line in path.read_text().splitlines():
        r = json.loads(line)
        k = KEY[r["id"]]
        doc = {"reaction_b_kn": k["answers"][0], "max_moment_knm": k["answers"][1], "kind": k["variant"]}
        got = utils.sketchbench_process_results(doc, [r["reply"] or ""])
        assert got["accuracy"] == got[f"accuracy_{k['variant']}"] == float(_ok(parse_answer(r["reply"] or ""), k["answers"])), r["id"]
