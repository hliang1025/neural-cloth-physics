"""Check contacts at every substep and report frame-end contact counts."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from neural_cloth.physics.collisions import demo_sphere
from neural_cloth.physics.config import SimulationConfig
from neural_cloth.physics.mesh import initialize_cloth
from neural_cloth.physics.solver import XPBDSolver, max_strain


def release(cfg, sphere=None):
    mesh, state = initialize_cloth(cfg)
    solver = XPBDSolver(mesh)
    depth = peak = 0.
    first = [None, None]
    counts = [0, 0]
    free = state.inv_masses > 0
    for frame in range(1, cfg.frames+1):
        for _ in range(cfg.substeps):
            solver.substep(state, cfg, sphere=sphere)
            p = state.positions
            assert np.isfinite(p).all() and np.isfinite(state.velocities).all()
            assert np.array_equal(p[mesh.pins], mesh.rest_positions[mesh.pins])
            gaps = [p[free, 1] - cfg.floor_y]
            if sphere:
                gaps.append(np.linalg.norm(p[free] - sphere.center, axis=1) - sphere.radius)
            depth = max(depth, *(-gap.min() for gap in gaps))
        peak = max(peak, max_strain(p, mesh.stretch))
        for i, gap in enumerate(gaps):
            num = int(np.sum(gap <= 1e-10))
            if num and first[i] is None:
                first[i] = frame
            counts[i] = max(counts[i], num)
    print(f"substeps={cfg.substeps} sweeps={cfg.iterations} radius={sphere.radius if sphere else 'off'} first frames {first} "
          f"peak counts {counts} penetration={depth:.3g} m stretch={peak:.3%}", flush=True)
    assert depth < 1e-9 and (first[1] if sphere else first[0])


if __name__ == "__main__":
    config = SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")
    for ball in (None, demo_sphere(config.floor_y), demo_sphere(config.floor_y, .30)):
        release(config, ball)
    for tuned in (replace(config, iterations=24), replace(config, substeps=8)):
        release(tuned, demo_sphere(config.floor_y))
