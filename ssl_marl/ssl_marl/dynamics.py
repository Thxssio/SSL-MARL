"""Robot dynamics randomisation (domain randomisation of the simulated robot model).

The real robot is not the default ER-Force robot: different mass, motors, wheels, battery
level and kicker. Training on one fixed model makes the policy over-fit to it. Here every
episode draws a new robot model and the simulator rebuilds the robots with it
(``SimCore.set_team_specs``). The policy does NOT observe these values: it has to cope with
them (the action history and the observed velocities let it infer them on the fly).

Spec values are multipliers of the ER-Force defaults (``SimCore.default_specs()``), except
keys listed in ``ABSOLUTE`` which are drawn in their own unit.

In the simulator (no ``simulation_limits`` in the specs) the commanded velocity is tracked
with the *strategy* accelerations x2; together with the internal damping they also set the
top speed the robot really reaches. Mass changes collisions and the ball interaction.
"""
from __future__ import annotations

import numpy as np

ABSOLUTE = {"shot_linear_max"}  # m/s

PRESETS = {
    "none": {},
    # a broad family around the default robot: slower / faster, heavier / lighter, weaker kicker
    "randomized": {
        "a_speedup_f": (0.5, 1.3),
        "a_speedup_s": (0.5, 1.3),
        "a_brake_f": (0.5, 1.3),
        "a_brake_s": (0.5, 1.3),
        "a_speedup_phi": (0.6, 1.3),
        "a_brake_phi": (0.6, 1.3),
        "mass": (0.8, 1.4),
        "dribbler_width": (0.8, 1.1),
        "shot_linear_max": (4.0, 6.5),
    },
}


def make_spec(spec) -> dict:
    """spec: None | preset name | dict {key: (lo, hi)} (optionally with "preset" + overrides)."""
    if spec is None:
        return {}
    if isinstance(spec, str):
        return dict(PRESETS[spec])
    spec = dict(spec)
    base = dict(PRESETS[spec.pop("preset")]) if "preset" in spec else {}
    base.update({k: tuple(v) for k, v in spec.items()})
    return base


class DynamicsRandomizer:
    def __init__(self, spec, defaults: dict[str, float]):
        self.ranges = make_spec(spec)
        unknown = set(self.ranges) - set(defaults)
        if unknown:
            raise ValueError(f"unknown robot spec(s): {sorted(unknown)}; known: {sorted(defaults)}")
        self.defaults = dict(defaults)
        self.enabled = bool(self.ranges)
        self.current = dict(defaults)

    def sample(self, rng: np.random.Generator) -> dict[str, float]:
        out = {}
        for k, (lo, hi) in self.ranges.items():
            v = float(rng.uniform(lo, hi))
            out[k] = v if k in ABSOLUTE else v * self.defaults[k]
        self.current = {**self.defaults, **out}
        return out
