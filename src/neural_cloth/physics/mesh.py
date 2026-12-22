"""Regular cloth rest surface and distance constraints in SI units."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .config import SimulationConfig
from .state import ParticleState


@dataclass(frozen=True)
class EdgeGroup:
    pairs: NDArray[np.int64]
    rest_lengths: NDArray[np.float64]


@dataclass(frozen=True)
class ClothMesh:
    rest_positions: NDArray[np.float64]
    triangles: NDArray[np.int64]
    stretch: EdgeGroup
    shear: EdgeGroup
    bend: EdgeGroup
    pins: NDArray[np.int64]


def _surface(config: SimulationConfig):
    """Rows advance along +Z, columns along +X. Faces point along +Y."""
    n = config.grid_size
    half = config.side_length / 2
    axis = np.linspace(-half, half, n)
    x, z = np.meshgrid(axis, axis, indexing="xy")
    positions = np.column_stack((x.ravel(), np.full(n*n, config.height), z.ravel()))
    ids = np.arange(n*n, dtype=np.int64).reshape(n, n)
    a, b = ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel()
    c, d = ids[1:, :-1].ravel(), ids[1:, 1:].ravel()
    faces = np.vstack((np.column_stack((a, c, b)), np.column_stack((b, c, d))))
    return positions, ids, faces


def _edges(positions, *directions) -> EdgeGroup:
    """Each direction supplies aligned endpoint grids, lower ID first."""
    pairs = np.vstack([
        np.column_stack((start.ravel(), end.ravel()))
        for start, end in directions
    ])
    i, j = pairs.T
    lengths = np.linalg.norm(positions[j] - positions[i], axis=1)
    return EdgeGroup(pairs, lengths)


def build_mesh(config: SimulationConfig) -> ClothMesh:
    """Build unique undirected constraints independently of face diagonals."""
    p, ids, faces = _surface(config)
    stretch = _edges(p, (ids[:, :-1], ids[:, 1:]), (ids[:-1], ids[1:]))
    shear = _edges(p, (ids[:-1, :-1], ids[1:, 1:]), (ids[:-1, 1:], ids[1:, :-1]))
    bend = _edges(p, (ids[:, :-2], ids[:, 2:]), (ids[:-2], ids[2:]))
    return ClothMesh(p, faces, stretch, shear, bend, ids[0, [0, -1]])


def initialize_cloth(config: SimulationConfig) -> tuple[ClothMesh, ParticleState]:
    """Copy rest geometry into an independent dynamic state and pin two corners."""
    mesh = build_mesh(config)
    state = ParticleState.allocate(config)
    state.positions[:] = mesh.rest_positions
    state.inv_masses[mesh.pins] = 0.0
    return mesh, state
