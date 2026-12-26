"""Answers the tolerance can't judge alone.

SketchBench accepts +-2 %, so that nobody fails for rounding the reactions on the way. That also
lets a few wrong answers in: in the first real run a model worked out 22.75 and 23.0 kN*m, called
22.75 the largest, and passed. An answer inside the tolerance but more than 0.5 % off is therefore
never counted silently. Somebody reads the reply and writes the verdict into `review.json` next to it:

    {"sb2027-0059-d": {"right": false, "why": "..."}}

Only those answers can be reviewed. The score of all others is out of anybody's hands.
"""

from __future__ import annotations

import json
from pathlib import Path

CLOSE = 0.005           # an answer rounded to three digits is never farther off than this


def borderline(got, expected) -> bool:
    """Is the farthest number of an accepted answer more than CLOSE away?"""
    return max(abs(float(g) / e - 1) for g, e in zip(got, expected)) > CLOSE


def read_reviews(folder: str | Path, candidates: set[str]) -> dict[str, dict]:
    path = Path(folder) / "review.json"
    if not path.exists():
        return {}
    reviews = json.loads(path.read_text(encoding="utf-8"))
    if extra := sorted(set(reviews) - candidates):
        raise ValueError(f"{path}: {', '.join(extra)} is not a borderline answer, so its score can't be changed by hand")
    for i, v in reviews.items():
        if not isinstance(v.get("right"), bool) or not str(v.get("why", "")).strip():
            raise ValueError(f"{path}: {i} needs 'right' (true or false) and 'why'")
    return reviews


def read_verdicts(folder: str | Path, what: str, allowed: set[str]) -> dict[str, bool]:
    """What a person found in the replies of a run, from `reading.json` next to them."""
    path = Path(folder) / "reading.json"
    if not path.exists():
        return {}
    v = json.loads(path.read_text(encoding="utf-8"))
    if extra := sorted(set(v) - allowed):
        raise ValueError(f"{path}: {', '.join(extra)} is not one of the replies to be read")
    for i, x in v.items():
        if not isinstance(x.get(what), bool) or not str(x.get("why", "")).strip():
            raise ValueError(f"{path}: {i} needs '{what}' (true or false) and 'why'")
    return {i: x[what] for i, x in v.items()}
