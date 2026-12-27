"""Unconstrained motion predictor for a single physics substep."""

from math import exp

import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig
from .state import ParticleState


def predict_substep(
    state: ParticleState,
    config: SimulationConfig,
    forces: NDArray[np.float64] | None = None,
) -> None:
    """Advance positions and velocities in place, before XPBD projection.

    Optional forces are per-particle XYZ vectors in newtons, excluding gravity.
    Zero inverse mass marks a stationary pin. Call once per physics substep.
    """
    h = config.dt
    free = state.inv_masses > 0
    velocity = state.velocities[free]
    velocity[:, 1] += h * config.gravity_y
    if forces is not None:
        if forces.shape != state.positions.shape or not np.isfinite(forces).all():
            raise ValueError("Expected one finite XYZ force per particle")
        velocity += h * state.inv_masses[free, None] * forces[free]

    # Exact decay for the drag-only part of this split update.
    velocity *= exp(-config.damping * h)
    state.velocities[~free] = 0.0
    state.velocities[free] = velocity
    state.positions[free] += h * velocity
