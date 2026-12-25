"""Wrong answers with their drawings, for the appendix of a paper.

    python -m evals.examples results/*/ --kind almost --n 12 --out examples

Writes the figures as the model saw them (PDF for LaTeX, PNG to look at), `examples.csv` with every
number, and `examples.tex` to \\input after \\appendix (needs graphicx). It takes
answers that fell into the trap of the kind first, turn by turn from every model,
and no beam twice while there are others. Nothing in these files says who made them.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from .compare import TRAPS, load, pairs
from .hard import KINDS, HardRun, draw


def plain(s: str) -> str:
    """A line of a reply without its markdown and LaTeX. Changes no word and no number."""
    s = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", s)
    for a, b in ((r"\cdot", "·"), (r"\times", "×"), (r"\approx", "≈"), (r"\implies", "=>"), (r"\,", " "), (r"\;", " "), (r"\ ", " ")):
        s = s.replace(a, b)
    s = re.sub(r"^\s*(?:[-*#>]+|\d+\.)\s+", "", s)
    s = re.sub(r"\*\*|\$|`|(?<!\d)\*(?!\s)|(?<=[^\s\d])\*", "", s)          # a * between numbers is a multiplication
    return re.sub(r"\s+", " ", s).strip()


def quote(reply: str, limit: int = 230) -> str:
    """A sentence in which the model itself speaks of symmetry: the first that says something, not a heading or a question."""
    said = [x for line in reply.splitlines() if re.search("symmetr", line, re.I)
            for x in re.split(r"(?<=[a-z)*][.!?])\s+(?=[A-Z])", plain(line)) if re.search("symmetr", x, re.I)]
    if not said:
        return ""
    claims = [x for x in said if "?" not in x and re.search(r"\b(is|are|occurs|reaches|equals?|must)\b", x)]
    s = next((x for x in claims if not x.endswith(":")), (claims or said)[0])
    return s if len(s) <= limit else s[:limit].rsplit(" ", 1)[0] + " [...]"


def choose(runs: list[HardRun], kind: str, n: int) -> list[tuple[HardRun, str]]:
    queues = []
    for r in runs:
        wrong = [i for i, t in r.tasks.items() if t.variant == kind and not r.right.get(i, True) and r.rows[i]["parsed"]]
        queues.append(sorted(wrong, key=lambda i: (r.slip(i) not in TRAPS[kind], i)))
    out, used = [], set()
    while len(out) < n and any(queues):
        for r, q in zip(runs, queues):
            if q and len(out) < n:
                i = next((i for i in q if i not in used and r.slip(i) in TRAPS[kind]), q[0])
                q.remove(i)
                used.add(i)
                out.append((r, i))
    return out


def num(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".")


TEX = str.maketrans({"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "%": r"\%", "&": r"\&", "#": r"\#", "_": r"\_", "$": r"\$",
                     "^": r"\^{}", "~": r"\~{}", "·": r"\,$\cdot$\,", "×": r"$\times$", "≈": r"$\approx$", "=": "$=$", ">": "$>$", "<": "$<$",
                     "≤": r"$\le$", "≥": r"$\ge$", "→": r"$\to$", "°": r"$^\circ$", "−": "$-$", "–": "--", "—": "---", "“": "``", "”": "''",
                     "’": "'", "Σ": r"$\Sigma$", "∑": r"$\sum$"})


def tex(s: str) -> str:
    return s.translate(TEX).encode("ascii", "ignore").decode()


def write(chosen: list[tuple[HardRun, str]], out: str | Path, words: dict[str, HardRun] | None = None) -> Path:
    import matplotlib.pyplot as plt
    out, words = Path(out), words or {}
    (out / "figures").mkdir(parents=True, exist_ok=True)
    rows, blocks = [], []
    for k, (r, i) in enumerate(chosen, 1):
        t, (rb, m), (gb, gm) = r.tasks[i], r.tasks[i].answers, r.rows[i]["parsed"]
        fig, _ = draw(t)
        fig.savefig(out / "figures" / f"{i}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
        fig.savefig(out / "figures" / f"{i}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        said = quote(r.rows[i]["reply"])
        w = words.get(r.name)
        also = "" if w is None or i not in w.right else "right" if w.right[i] else "wrong"
        rows.append({"example": k, "task": i, "kind": t.variant, "model": r.name, "run_finished": r.meta.get("finished", ""),
                     "span_m": t.span, "loads_kN_at_m": "; ".join(f"{ld.p:g} at {ld.x:g}" for ld in t.loads),
                     "right_R_B_kN": round(rb, 3), "right_M_max_kNm": round(m, 3), "model_R_B_kN": gb, "model_M_max_kNm": gm,
                     "moment_error_percent": round(100 * (gm / m - 1), 1), "slip": r.slip(i), "same_beam_in_words": also, "model_said": said})
        text = (rf"\textbf{{Example {k}}} ({tex(r.name)}). Correct: $R_B = {num(rb)}$\,kN, $M_{{\max}} = {num(m)}$\,kN\,m. "
                rf"The model: $R_B = {num(gb)}$\,kN, $M_{{\max}} = {num(gm)}$\,kN\,m.")
        if also:
            text += f" The same beam in words: {also}."
        if said:
            text += "\n" + rf"\emph{{``{tex(said)}''}}"
        blocks.append("\\noindent\\begin{minipage}{\\linewidth}\\footnotesize\n"
                      f"\\includegraphics[width=\\linewidth]{{figures/{i}.pdf}}\\\\[2pt]\n{text}\n\\end{{minipage}}\\par\\bigskip\n")
    with open(out / "examples.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (out / "examples.tex").write_text("% Quotes are the models' own words, without markdown and LaTeX markup.\n" + "\n".join(blocks))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.examples", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--kind", choices=KINDS, default="almost")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", default="examples")
    a = ap.parse_args(argv)
    runs = load(a.runs)
    chosen = choose([r for r in runs if not (r.text or r.marked)], a.kind, a.n)
    if not chosen:
        raise SystemExit("No wrong answers of this kind in these folders.")
    write(chosen, a.out, {d.name: w for d, w in pairs(runs)})
    print(f"{len(chosen)} examples in {a.out}/" + ("" if len(chosen) == a.n else f", there are no more than that (asked for {a.n})"))


if __name__ == "__main__":
    main()
