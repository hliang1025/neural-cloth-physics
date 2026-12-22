"""Mutable particle buffers. Mesh generation supplies coordinates and pins."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig


@dataclass
class ParticleState:
    positions: NDArray[np.float64]
    velocities: NDArray[np.float64]
    inv_masses: NDArray[np.float64]

    @classmethod
    def allocate(cls, config: SimulationConfig):
        """Reserve zeroed coordinates and assign equal masses before pinning."""
        n = config.grid_size ** 2
        return cls(
            np.zeros((n, 3), dtype=np.float64),
            np.zeros((n, 3), dtype=np.float64),
            np.full(n, n / config.total_mass, dtype=np.float64),
        )
