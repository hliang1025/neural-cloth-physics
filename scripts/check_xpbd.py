"""Measure peak edge strain over identical releases, without floor contact."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from neural_cloth.physics.config import SimulationConfig
from neural_cloth.physics.mesh import initialize_cloth
from neural_cloth.physics.solver import XPBDSolver, max_strain


def run(config, shear=True):
    mesh, state = initialize_cloth(config)
    solver = XPBDSolver(mesh)
    stretch_peak = shear_peak = 0.
    for _ in range(config.frames):
        for _ in range(config.substeps):
            solver.substep(state, config, shear=shear, bend=False, floor=False)
        assert np.isfinite(state.positions).all()
        np.testing.assert_array_equal(state.positions[mesh.pins], mesh.rest_positions[mesh.pins])
        stretch_peak = max(stretch_peak, max_strain(state.positions, mesh.stretch))
        shear_peak = max(shear_peak, max_strain(state.positions, mesh.shear))
    return stretch_peak, shear_peak


if __name__ == "__main__":
    base = SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")
    for name, config, shear in [
        ("baseline", base, True),
        ("8 sweeps", replace(base, iterations=8), True),
        ("16 sweeps", replace(base, iterations=16), True),
        ("one sweep", replace(base, iterations=1), True),
        ("no shear", base, False),
        ("soft", replace(base, stretch_compliance=1e-2, shear_compliance=1e-2), True),
    ]:
        a, b = run(config, shear)
        print(f"{name:12}  peak stretch {a:.3%}  peak diagonal {b:.3%}", flush=True)
