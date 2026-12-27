"""Text-only engineering tasks with programmatically computed ground truth.

Each task carries: a prompt written the way a reviewer would accept it
(all data given, units explicit, one unambiguous numeric answer), the
reference answer computed from first principles in code, a relative
tolerance, and a rubric for grading the reasoning, not just the number.

The tolerances were checked with go-no-go (tunasahin.com/projects/go-no-go), which found
that the shaft task accepted the wrong failure theory and the vessel task refused the
ASME formula. Both were changed on 24 December 2026; no model had been run on them.
The vessel task says which stress to use since 27 December 2026: von Mises gives a thinner wall.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Task:
    id: str
    topic: str
    prompt: str
    answer: float
    unit: str
    rel_tol: float = 0.01
    rubric: tuple[str, ...] = field(default_factory=tuple)


def _bolt_torque() -> float:
    d, p, sp, k = 12.0, 1.75, 580.0, 0.20             # ISO 898-1: 580 MPa up to M16, 600 above
    at = math.pi / 4 * (d - 0.9382 * p) ** 2          # mm^2
    fi = 0.75 * at * sp                               # N
    return k * fi * d / 1000.0                        # N*m


def _shaft_diameter() -> float:
    power, rpm, m, sy, n = 7500.0, 960.0, 80_000.0, 420.0, 2.5
    t = power / (2 * math.pi * rpm / 60) * 1000       # N*mm
    return (16 * n / (math.pi * sy) * math.sqrt(4 * m**2 + 3 * t**2)) ** (1 / 3)


def _pin_fin() -> float:
    k, h, d, length, tb, tinf = 200.0, 40.0, 0.005, 0.06, 95.0, 25.0
    p, a = math.pi * d, math.pi * d**2 / 4
    m = math.sqrt(h * p / (k * a))
    return math.sqrt(h * p * k * a) * (tb - tinf) * math.tanh(m * length)  # W


def _vessel_thickness() -> float:
    p, d, sy, n = 2.0, 800.0, 250.0, 3.0              # MPa, mm, MPa, -
    return p * (d / 2) / (sy / n)                     # mm (hoop stress governs)


def _natural_frequency() -> float:
    e, b, h, length, rho = 70e9, 0.03, 0.005, 0.40, 2700.0
    i = b * h**3 / 12
    mu = rho * b * h
    beta_l = 1.875104                                  # first cantilever mode
    return beta_l**2 / (2 * math.pi * length**2) * math.sqrt(e * i / mu)  # Hz


TASKS: tuple[Task, ...] = (
    Task(
        id="bolt-torque-m12",
        topic="bolted joints",
        prompt=(
            "An M12 x 1.75 class 8.8 bolt (proof strength 580 MPa) clamps a reusable "
            "joint. It is preloaded to 75 % of its proof load and tightened dry with a "
            "nut factor K = 0.20. Using the ISO tensile stress area, what tightening "
            "torque is required? Give the answer in N*m."
        ),
        answer=_bolt_torque(), unit="N*m",
        rubric=("uses At = pi/4 (d - 0.9382 p)^2, not the nominal area",
                "preload Fi = 0.75 * At * Sp",
                "torque T = K * Fi * d with consistent units"),
    ),
    Task(
        id="shaft-min-diameter",
        topic="shaft design",
        prompt=(
            "A solid steel shaft transmits 7.5 kW at 960 rpm and carries a bending "
            "moment of 80 N*m at its critical section. The material yield strength is "
            "420 MPa. Using the distortion-energy (von Mises) theory with a static "
            "safety factor of 2.5, find the minimum shaft diameter in mm."
        ),
        answer=_shaft_diameter(), unit="mm",
        rubric=("converts power and speed to torque correctly",
                "combines bending and torsion as sqrt(sigma^2 + 3 tau^2)",
                "applies the safety factor to the yield strength"),
    ),
    Task(
        id="pin-fin-heat-rate",
        topic="heat transfer",
        prompt=(
            "An aluminium pin fin (k = 200 W/m*K) of diameter 5 mm and length 60 mm "
            "protrudes from a wall at 95 C into air at 25 C with h = 40 W/m^2*K. "
            "Assuming an adiabatic tip, what is the heat rate from the fin in W?"
        ),
        answer=_pin_fin(), unit="W",
        rubric=("m = sqrt(hP / kA) with P = pi d and A = pi d^2 / 4",
                "q = sqrt(hPkA) * theta_b * tanh(mL)",
                "keeps SI units (m, not mm) throughout"),
    ),
    Task(
        id="vessel-wall-thickness",
        topic="pressure vessels",
        prompt=(
            "A thin-walled cylindrical air receiver of 800 mm internal diameter operates "
            "at 2.0 MPa gauge. The steel yields at 250 MPa and a safety factor of 3 on "
            "yield is required, applied to the hoop stress alone. Ignoring corrosion allowance and weld efficiency, what "
            "is the minimum wall thickness in mm?"
        ),
        answer=_vessel_thickness(), unit="mm",
        rel_tol=0.02,                                  # the ASME formula, pr/(S - 0.6p), is 1.5 % higher
        rubric=("identifies hoop stress (pr/t) as governing, not longitudinal",
                "uses the radius, not the diameter",
                "allowable stress = Sy / n"),
    ),
    Task(
        id="cantilever-first-mode",
        topic="vibrations",
        prompt=(
            "An aluminium strip (E = 70 GPa, density 2700 kg/m^3) 30 mm wide and 5 mm "
            "thick is clamped as a 400 mm long cantilever, bending about its weak axis. "
            "Using Euler-Bernoulli beam theory, what is its first natural frequency in Hz?"
        ),
        answer=_natural_frequency(), unit="Hz",
        rubric=("uses the weak-axis second moment b h^3 / 12",
                "mass per unit length rho * b * h",
                "first cantilever eigenvalue beta*L = 1.875"),
    ),
)


def by_id(task_id: str) -> Task:
    for t in TASKS:
        if t.id == task_id:
            return t
    raise KeyError(task_id)
