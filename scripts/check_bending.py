"""Compare bending settings during the same two-pin release."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from neural_cloth.physics.config import SimulationConfig
from neural_cloth.physics.mesh import initialize_cloth
from neural_cloth.physics.solver import XPBDSolver, max_strain, rms_turn_degrees


def measure(config, enabled):
    mesh, state = initialize_cloth(config)
    solver = XPBDSolver(mesh)
    peaks = np.zeros(3)
    for _ in range(config.frames):
        for _ in range(config.substeps):
            solver.substep(state, config, bend=enabled, floor=False)
        p = state.positions
        np.testing.assert_array_equal(p[mesh.pins], mesh.rest_positions[mesh.pins])
        peaks = np.maximum(peaks, [max_strain(p, mesh.stretch), max_strain(p, mesh.bend),
                                   rms_turn_degrees(p, mesh.bend)])
    if not np.isfinite(peaks).all():
        raise ValueError("Invalid release metrics")
    return peaks


if __name__ == "__main__":
    base = SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")
    print("Peak values over the release")
    for value in (None, 1e-2, base.bend_compliance, 0.):
        cfg = base if value is None else replace(base, bend_compliance=value)
        stretch, chord, turn = measure(cfg, value is not None)
        name = "off" if value is None else f"{value:g}"
        print(f"Bend {name:6}  stretch {stretch:.3%}  chord {chord:.3%}  "
              f"RMS turn {turn:.2f} deg", flush=True)
