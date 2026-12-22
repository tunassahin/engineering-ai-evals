"""Image-grounded beam tasks with controlled perturbations.

Every task is a simply supported beam drawn as an engineering sketch, with
point loads and dimensions printed *only in the image*. The text prompt is
identical for every variant, so a model can only answer correctly by
reading the figure.

For each base task we also render a *perturbed* variant in which one load
is changed in magnitude and position. A model that really reads the
drawing gets both right; a model that pattern-matches the prompt, or
anchors on a "typical" textbook answer, gets the perturbed one wrong.
Ground truth comes from statics, computed in code for every variant.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

PROMPT = (
    "The figure shows a simply supported beam with a pin at A and a roller at B. "
    "Using only the loads and dimensions shown in the figure, find (1) the vertical "
    "reaction at B in kN and (2) the maximum bending moment in the beam in kN*m. "
    "Answer as two numbers."
)


@dataclass(frozen=True)
class Load:
    p: float  # kN, downward
    x: float  # m from A


@dataclass(frozen=True)
class BeamTask:
    id: str
    span: float
    loads: tuple[Load, ...]
    variant: str  # "original", "perturbed" or "distractor"
    note: str = ""  # extra text drawn in the figure that must not change the answer

    @property
    def reaction_b(self) -> float:
        return sum(ld.p * ld.x for ld in self.loads) / self.span

    @property
    def reaction_a(self) -> float:
        return sum(ld.p for ld in self.loads) - self.reaction_b

    def moment_at(self, x: float) -> float:
        return self.reaction_a * x - sum(ld.p * (x - ld.x) for ld in self.loads if ld.x < x)

    @property
    def max_moment(self) -> float:
        # for point loads the moment diagram is piecewise linear: max at a load point
        return max(self.moment_at(ld.x) for ld in self.loads)

    @property
    def answers(self) -> tuple[float, float]:
        return (self.reaction_b, self.max_moment)

    @property
    def image(self) -> str:
        return f"images/{self.id}.png"


def _base_task(rng: random.Random, name: str) -> BeamTask:
    span = rng.choice([4.0, 5.0, 6.0, 8.0])
    n_loads = rng.choice([1, 2, 2, 3])
    xs = sorted(rng.sample([i * 0.5 for i in range(1, int(span / 0.5))], n_loads))
    loads = tuple(Load(float(rng.choice([5, 8, 10, 12, 15, 20])), x) for x in xs)
    return BeamTask(name, span, loads, "original")


def _base_tasks(n: int, seed: int) -> list[BeamTask]:
    rng = random.Random(seed)
    return [_base_task(rng, f"beam-{k + 1:02d}") for k in range(n)]


MIN_ANSWER_SHIFT = 0.10  # both answers must move by at least 10 %


def _perturb(task: BeamTask, rng: random.Random) -> BeamTask:
    """Change one load's magnitude and move it, keeping the drawing plausible.

    Retries until *both* answers shift by at least MIN_ANSWER_SHIFT, so a
    perturbed twin can never be passed with the original image's answer.
    """
    while True:
        loads = list(task.loads)
        i = rng.randrange(len(loads))
        taken = {ld.x for j, ld in enumerate(loads) if j != i}
        free = [x * 0.5 for x in range(1, int(task.span / 0.5))
                if x * 0.5 not in taken and x * 0.5 != loads[i].x]
        new_p = rng.choice([p for p in (5.0, 8.0, 10.0, 12.0, 15.0, 20.0)
                            if p != loads[i].p])
        loads[i] = Load(new_p, rng.choice(free))
        loads.sort(key=lambda ld: ld.x)
        cand = BeamTask(task.id + "-perturbed", task.span, tuple(loads), "perturbed")
        if all(abs(c - o) > MIN_ANSWER_SHIFT * abs(o)
               for c, o in zip(cand.answers, task.answers)):
            return cand


def build(n: int = 6, seed: int = 7) -> list[BeamTask]:
    """Deterministic task set: n originals followed by their perturbed twins."""
    base = _base_tasks(n, seed)
    rng = random.Random(seed + 1)
    return base + [_perturb(t, rng) for t in base]


def render(task: BeamTask, out_dir: str | Path, headroom: bool = False) -> Path:
    """Draw the beam sketch. Values appear only in the image, never in the prompt.

    ``headroom`` adds a band above the loads where a note can sit without
    touching a load label; SketchBench uses it for every variant so the frame
    size does not reveal which images carry a note.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon

    L = task.span
    top = 2.1 if headroom else 1.4
    fig, ax = plt.subplots(figsize=(8, 3.2 * (top + 1.4) / 2.8))
    ax.plot([0, L], [0, 0], color="black", lw=6, solid_capstyle="butt")
    ax.add_patch(Polygon([[0, -0.05], [-0.18, -0.38], [0.18, -0.38]], closed=True,
                         fc="white", ec="black", lw=1.5))
    ax.add_patch(Circle((L, -0.2), 0.15, fc="white", ec="black", lw=1.5))
    ax.plot([L - 0.3, L + 0.3], [-0.38, -0.38], color="black", lw=1.5)
    ax.text(0, -0.62, "A", ha="center", fontsize=12, weight="bold")
    ax.text(L, -0.62, "B", ha="center", fontsize=12, weight="bold")

    for ld in task.loads:
        ax.annotate("", xy=(ld.x, 0.06), xytext=(ld.x, 1.0),
                    arrowprops=dict(arrowstyle="-|>", lw=2, color="#c0392b"))
        ax.text(ld.x, 1.08, f"{ld.p:g} kN", ha="center", fontsize=11, color="#c0392b")

    # chained dimension line from A through each load to B
    stations = [0.0] + [ld.x for ld in task.loads] + [L]
    y = -0.95
    for a, b in zip(stations[:-1], stations[1:]):
        if b - a < 1e-9:
            continue
        ax.annotate("", xy=(a, y), xytext=(b, y),
                    arrowprops=dict(arrowstyle="<->", lw=1, color="#34495e"))
        ax.text((a + b) / 2, y - 0.2, f"{b - a:g} m", ha="center", fontsize=10,
                color="#34495e")
    for s in stations:
        ax.plot([s, s], [y - 0.08, -0.45], color="#95a5a6", lw=0.6)

    if task.note:
        ax.text(L + 0.55, top - 0.05, task.note, ha="right", va="top", fontsize=9.5,
                family="monospace", color="#2c3e50",
                bbox=dict(boxstyle="round,pad=0.35", fc="#f4f6f7", ec="#95a5a6", lw=0.8))

    ax.set_xlim(-0.6, L + 0.6)
    ax.set_ylim(-1.4, top)
    ax.axis("off")
    out = Path(out_dir) / f"{task.id}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    import json

    tasks = build()
    for t in tasks:
        render(t, "images")
    manifest = [{"id": t.id, "variant": t.variant, "image": t.image, "prompt": PROMPT,
                 "answers": [round(a, 4) for a in t.answers], "units": ["kN", "kN*m"]}
                for t in tasks]
    Path("images/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"rendered {len(tasks)} images to images/")


if __name__ == "__main__":
    main()
