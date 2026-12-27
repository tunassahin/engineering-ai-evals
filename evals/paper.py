"""SketchBench paper: does the missing dimension fare differently on a sheet that was printed, scanned or photographed?

The plates of `evals.holes`, on an A4 sheet with a frame and a title block. Every
plate comes with all numbers and with one missing, and each of the two in three looks:

* ``sheet`` - the sheet as the computer draws it;
* ``scan``  - printed and scanned in grey: slightly turned, soft, with specks and a streak;
* ``photo`` - printed, folded and photographed at an angle, with uneven light.

The looks are computed, no paper was involved. The same plate gets the same turn,
light and noise with and without the number, so the number is all that differs.

    python -m evals.paper build --out sketchbench-paper
    python -m evals.paper report sketchbench-paper results/<model>-paper
"""

from __future__ import annotations

import argparse
import functools
import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import holes
from .stats import sign_test

LOOKS, KINDS = ("sheet", "scan", "photo"), ("full", "gap")
SUITE, VERSION = "sketchbench-paper", "0.1"
W, H, DPI = 1754, 1240, 150                     # A4 on its side
OUT = {"sheet": (W, H), "scan": (W, H), "photo": (1840, 1380)}
QUALITY = {"sheet": 95, "scan": 60, "photo": 75}
NEIGHBOUR = ("the next number in the gap", "the number before in the gap", "moved the later numbers up",
             "a neighbour's number in the gap and another step wrong")
UNREADABLE = re.compile(r"illegib|unreadab|\bfaded\b|\bsmudg|\bblurr|(?:can't|cannot|hard to|not) (?:be )?(?:read|make out)\b|not (?:legible|readable)", re.I)


@dataclass(frozen=True)
class Sheet(holes.Plate):
    look: str = "sheet"


def build_paper(n: int, seed: int) -> list[Sheet]:
    """n plates x 2 kinds x 3 looks. Deterministic in (n, seed)."""
    out = []
    for p in holes.build_holes(n, seed):
        if p.kind in KINDS:
            base = p.id.rsplit("-", 1)[0].replace("ho", "pa", 1)
            out += [Sheet(f"{base}-{look}-{p.kind}", p.steps, p.height, p.dia, p.kind, p.at, p.wrong, look) for look in LOOKS]
    return out


# --- the sheet -------------------------------------------------------------------

def _font():
    """The font that comes with matplotlib, so that the sheets look the same on every computer."""
    import matplotlib
    matplotlib.use("Agg")
    return matplotlib.rc_context({"font.family": "DejaVu Sans"})


def _grey(fig, **kw) -> np.ndarray:
    import matplotlib.pyplot as plt
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", **kw)
    plt.close(fig)
    return np.asarray(Image.open(buf).convert("L"))


@functools.lru_cache(maxsize=1)
def _frame() -> np.ndarray:
    """Frame and title block, the same on every sheet. Nothing in it answers the question."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 297)
    ax.set_ylim(0, 297 * H / W)
    ax.axis("off")
    x0, y0, x1, y1 = 10, 10, 287, 297 * H / W - 10
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="black", lw=2)
    a, b, c, top, mid = 147, 197, 247, 34, 22                  # title block, bottom right
    ax.plot([a, a, x1], [y0, top, top], color="black", lw=2)
    ax.plot([a, x1], [mid, mid], color="black", lw=0.8)
    for x in (b, c):
        ax.plot([x, x], [y0, top], color="black", lw=0.8)
    for x, y, head, text in ((a, mid, "Part", "Drilled plate"), (b, mid, "Material", "S235JR"), (c, mid, "Sheet", "1 of 1"),
                             (a, y0, "Units", "mm"), (b, y0, "General tolerances", "ISO 2768-m"), (c, y0, "Surface", "as rolled")):
        ax.text(x + 1.5, y + 11, head, fontsize=6, va="top")
        ax.text(x + 1.5, y + 3, text, fontsize=9.5, va="baseline")
    return _grey(fig, dpi=DPI)


def page(p: Sheet) -> np.ndarray:
    """The clean sheet in grey, before any look."""
    with _font():
        fig, _ = holes.draw(p)
        d = _grey(fig, dpi=108)
        out = _frame().copy()
    h, w = d.shape
    x, y = (W - w) // 2, 70 + (H - 70 - 212 - h) // 2          # between the top of the frame and the title block
    if y < 62 or x < 62:
        raise ValueError(f"{p.id}: the drawing doesn't fit the sheet")
    out[y:y + h, x:x + w] = np.minimum(out[y:y + h, x:x + w], d)
    return out


# --- the looks -------------------------------------------------------------------

def _soft(rng: np.random.Generator, size: tuple[int, int], cells: int) -> np.ndarray:
    """Slow, random light and dark between -1 and 1."""
    from PIL import Image
    w, h = size
    small = rng.uniform(-1, 1, (max(2, round(cells * h / w)) + 1, cells + 1)).astype(np.float32)
    return np.asarray(Image.fromarray(small).resize(size, Image.Resampling.BICUBIC))


def _coefficients(src, dst) -> list[float]:
    """Pillow's eight numbers for the projection that takes the corners `dst` of the result to `src` of the original."""
    m, v = [], []
    for (x, y), (u, w) in zip(dst, src):
        m += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -w * x, -w * y]]
        v += [u, w]
    return np.linalg.solve(np.array(m, float), np.array(v, float)).tolist()


def corners(look: str, rng: np.random.Generator) -> list[tuple[float, float]]:
    """Where the corners of the sheet end up in the picture."""
    w, h = OUT[look]
    if look == "sheet":
        return [(0, 0), (w, 0), (w, h), (0, h)]
    if look == "scan":
        t = np.radians(rng.choice([-1, 1]) * rng.uniform(0.3, 0.9))
        cx, cy, sx, sy = w / 2, h / 2, *rng.uniform(-5, 5, 2)
        return [(cx + (x - cx) * np.cos(t) - (y - cy) * np.sin(t) + sx, cy + (x - cx) * np.sin(t) + (y - cy) * np.cos(t) + sy)
                for x, y in ((0, 0), (w, 0), (w, h), (0, h))]
    a, b = 0.035 * w, (h - 0.93 * w * H / W) / 2               # the sheet fills 93 % of the width
    j = rng.uniform(-1, 1, (4, 2)) * (0.022 * w, 0.028 * h)
    return [(x + dx, y + dy) for (x, y), (dx, dy) in zip(((a, b), (w - a, b), (w - a, h - b), (a, h - b)), j)]


def wear(grey: np.ndarray, look: str, seed: int):
    """The clean sheet with one of the looks, as a Pillow image. Everything random comes from `seed` alone."""
    from PIL import Image, ImageFilter
    im = Image.fromarray(grey)
    if look == "sheet":
        return im.convert("RGB")
    rng = np.random.default_rng(seed)
    size = OUT[look]
    put = _coefficients([(0, 0), (W, 0), (W, H), (0, H)], corners(look, rng))

    def lay(layer, fill):
        return layer.transform(size, Image.Transform.PERSPECTIVE, put, Image.Resampling.BICUBIC, fillcolor=fill)

    if look == "scan":
        im = Image.blend(im, im.filter(ImageFilter.MinFilter(3)), 0.3) if rng.random() < 0.3 else im      # some printers print fat
        ink = np.asarray(lay(im.filter(ImageFilter.GaussianBlur(0.8)), 255), np.float32) / 255
        paper = 243 + 5 * _soft(rng, size, 5) + rng.normal(0, 5, ink.shape)
        black = 45 + 28 * _soft(rng, size, 9)                                            # toner isn't equally black everywhere
        out = black + ink * (paper - black)
        x = int(rng.uniform(0.05, 0.95) * size[0])
        out[:, x:x + 2] -= 22                                                           # dirt on the glass
        for _ in range(60):
            u, v, r = int(rng.integers(0, size[0] - 3)), int(rng.integers(0, size[1] - 3)), int(rng.integers(1, 3))
            out[v:v + r, u:u + r] -= rng.uniform(40, 130)
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).convert("RGB")

    ink = np.asarray(lay(im.filter(ImageFilter.GaussianBlur(0.7)), 255), np.float32) / 255
    mask = np.asarray(lay(Image.new("L", (W, H), 255), 0), np.float32) / 255
    fold = np.zeros((H, W), np.float32)                                                 # folded twice and opened again
    for i, line in ((1, W // 2), (0, H // 2)):
        d = (np.arange(fold.shape[i]) - line).astype(np.float32)
        ridge = 14 * np.exp(-(d / 2.2) ** 2) - 9 * np.exp(-((d - 9) / 7) ** 2)
        fold += ridge[None, :] if i else ridge[:, None]
    fold = np.asarray(lay(Image.fromarray(fold), 0), np.float32)
    paper = 232 + 3 * _soft(rng, size, 40) - fold
    black = 42 + 10 * _soft(rng, size, 8)
    desk = 96 + 14 * _soft(rng, size, 6) + 9 * np.repeat(rng.normal(0, 1, (size[1], 1)).astype(np.float32), size[0], 1)
    out = desk + mask * (black + ink * (paper - black) - desk)
    x, y = np.meshgrid(np.linspace(-1, 1, size[0], dtype=np.float32), np.linspace(-1, 1, size[1], dtype=np.float32))
    t = rng.uniform(0, 2 * np.pi)
    light = 0.90 + 0.13 * (x * np.cos(t) + y * np.sin(t)) + 0.04 * _soft(rng, size, 3)
    sx, sy = rng.choice([-1, 1]) * rng.uniform(0.7, 1.1), rng.uniform(-0.9, 0.9)         # shadow of whoever holds the phone
    light *= 1 - 0.28 / (1 + np.exp(((x - sx) ** 2 / 0.35 + (y - sy) ** 2 / 0.9 - 1) * 5))
    out = out[..., None] * light[..., None] * np.array([1.0, 0.975, 0.90 + 0.05 * rng.random()], np.float32)
    im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 0.9)))
    out = np.asarray(im, np.float32) + rng.normal(0, 4, (*out.shape[:2], 1)).astype(np.float32) + rng.normal(0, 2, out.shape).astype(np.float32)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def seed_of(p: Sheet) -> int:
    """One number for a plate and a look; the same with and without the missing dimension."""
    a, b, look, _ = p.id.split("-")
    return int(a[2:]) * 100_000 + int(b) * 10 + LOOKS.index(look)


def render(p: Sheet, out_dir: str | Path) -> Path:
    out = Path(out_dir) / f"{p.id}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    wear(page(p), p.look, seed_of(p)).save(out, quality=QUALITY[p.look])
    return out


def write_suite(n: int, seed: int, out: str | Path, images: bool = True) -> Path:
    """images/, prompts.jsonl (no answers; ids are never sent to the model) and key.json."""
    return holes.write_tasks(build_paper(n, seed), {"suite": SUITE, "version": VERSION, "n": n, "seed": seed}, out,
                             render if images else None, "jpg", lambda p: {"look": p.look})


# --- report ----------------------------------------------------------------------

class PaperRun(holes.HoleRun):
    SUITE, VERSION = SUITE, VERSION
    build, write = staticmethod(build_paper), staticmethod(write_suite)

    def of(self, look: str, kind: str) -> list[str]:
        return [i for i in self.ids(kind) if self.tasks[i].look == look]

    def neighbour(self, i: str) -> bool:
        return self.slip(i) in NEIGHBOUR


def lost(r: PaperRun, look: str):
    """`holes.lost` for one look."""
    part = {i: row for i, row in r.rows.items() if r.tasks[i].look == look}
    every, r.rows = r.rows, part
    try:
        return holes.lost(r, "full", "gap")
    finally:
        r.rows = every


def against_sheet(runs: list[PaperRun], look: str) -> tuple[int, int, int, float]:
    """Gaps answered in both looks, neighbour's numbers on the clean sheet and in this look, and p.
    The models are added up for each plate first: three answers on one plate are not three plates."""
    n = a = b = 0
    per: dict[str, int] = {}
    for r in runs:
        clean, other = ({i.split("-")[1]: r.neighbour(i) for i in r.of(k, "gap")} for k in ("sheet", look))
        for k in clean.keys() & other.keys():
            n, a, b = n + 1, a + clean[k], b + other[k]
            per[k] = per.get(k, 0) + other[k] - clean[k]
    return n, a, b, sign_test(list(per.values()))


def markdown(runs: list[PaperRun]) -> str:
    m = runs[0].meta["suite_meta"]
    out = [f"SketchBench paper v{m['version']}, seed {m['seed']}: {m['n']} plates, each with all numbers and with one missing, in three looks. "
           "The looks are computed. 95 % intervals in brackets.", "",
           "| Model | Look | All numbers | One missing | Lost by the gap | A neighbour's number in the gap | Mentions the missing number |", "|---|---|---|---|---|---|---|"]
    for r in runs:
        for look in LOOKS:
            full, gap, d = r.of(look, "full"), r.of(look, "gap"), lost(r, look)
            out.append(f"| {r.name}{'' if r.complete else ' *(unfinished)*'} | {look} | {holes.cell(full, r)} | {holes.cell(gap, r)} | "
                       + (f"{100 * d[1]:.0f} points ({100 * d[2]:.0f} to {100 * d[3]:.0f})" if d else "—")
                       + f" | {sum(map(r.neighbour, gap))} of {len(gap)} | {sum(map(r.says_so, gap))} of {len(gap)} |")
    out.append("")
    for look in LOOKS[1:]:
        n, a, b, p = against_sheet(runs, look)
        out.append(f"All models together, {look} against the clean sheet: a neighbour's number in {b} instead of {a} of {n} gaps, p = {p:.2g}.  ")
    k = sum(bool(UNREADABLE.search(r.rows[i]["reply"])) for r in runs for i in r.rows)
    out.append(f"Replies that call something hard to read (search for words): {k}.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evals.paper", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="draw the set")
    b.add_argument("--n", type=int, default=40, help="plates; every plate comes six times")
    b.add_argument("--seed", type=int, default=2032)
    b.add_argument("--out", default=SUITE)
    r = sub.add_parser("report", help="score finished runs")
    r.add_argument("suite")
    r.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print("wrote", write_suite(a.n, a.seed, a.out))
    else:
        print(markdown([PaperRun(f, a.suite) for f in a.runs]))


if __name__ == "__main__":
    main()
