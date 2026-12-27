"""The scorer in integrations/lmms_eval has to agree with the one here on every stored reply."""
import importlib.util
import json
from pathlib import Path

import pytest

from evals import hard
from evals.run_model import FORMAT, parse_answer
from evals.sketchbench import _ok

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("sketchbench_utils", ROOT / "integrations/lmms_eval/sketchbench/utils.py")
utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(utils)
RAW = sorted(p for p in (ROOT / "results").rglob("raw.jsonl") if "-hard" in p.parent.name)


@pytest.fixture(scope="module")
def key(tmp_path_factory):
    out = {}
    for seed in (2028, 2030):
        suite = hard.write_suite(40, seed, tmp_path_factory.mktemp("hard") / "suite", images=False)
        out |= json.loads((suite / "key.json").read_text())["key"]
    return out


def test_same_prompt():
    assert utils.FORMAT == FORMAT


@pytest.mark.parametrize("path", RAW, ids=lambda p: str(p.parent.relative_to(ROOT / "results")))
def test_same_verdict(path, key):
    for line in path.read_text().splitlines():
        r = json.loads(line)
        k = key[r["id"]]
        doc = {"reaction_b_kn": k["answers"][0], "max_moment_knm": k["answers"][1], "kind": k["variant"]}
        got = utils.sketchbench_process_results(doc, [r["reply"] or ""])
        assert got["accuracy"] == got[f"accuracy_{k['variant']}"] == float(_ok(parse_answer(r["reply"] or ""), k["answers"])), r["id"]
