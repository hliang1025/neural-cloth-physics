"""XPBD distance projection with deterministic, vertex-disjoint edge batches."""

import numpy as np

from .collisions import Sphere, project_contacts, resolve_velocity
from .config import SimulationConfig
from .integrator import predict_substep
from .mesh import ClothMesh, EdgeGroup
from .state import ParticleState


def edge_batches(edges: EdgeGroup):
    """Greedily color edges so each particle occurs at most once per batch."""
    used, groups = [], []
    for k, (i, j) in enumerate(edges.pairs):
        for vertices, group in zip(used, groups):
            if i not in vertices and j not in vertices:
                break
        else:
            vertices, group = set(), []
            used.append(vertices)
            groups.append(group)
        vertices.update((i, j))
        group.append(k)
    return [EdgeGroup(edges.pairs[g], edges.rest_lengths[g]) for g in groups]


def max_strain(positions, edges):
    i, j = edges.pairs.T
    lengths = np.linalg.norm(positions[i] - positions[j], axis=1)
    return np.max(np.abs(lengths / edges.rest_lengths - 1), initial=0.)


def rms_turn_degrees(positions, bend):
    """RMS change of direction along two-hop row/column chains, zero when flat."""
    if not len(bend.pairs):
        return 0.
    i, k = bend.pairs.T
    j = (i + k) // 2  # Row-major grid with an axial midpoint.
    left, right = positions[j] - positions[i], positions[k] - positions[j]
    cross = np.linalg.norm(np.cross(left, right), axis=1)
    dot = np.einsum("ij,ij->i", left, right)
    valid = (cross > 0) | (dot != 0)
    if not valid.any():
        return np.nan
    angles = np.arctan2(cross[valid], dot[valid])
    return np.degrees(np.sqrt(np.mean(angles**2)))


def project_batch(state, edges, alpha, multipliers):
    """One Gauss-Seidel color. Alpha is compliance divided by h squared."""
    i, j = edges.pairs.T
    p, w = state.positions, state.inv_masses
    delta = p[i] - p[j]
    length = np.sqrt(np.einsum("ij,ij->i", delta, delta))
    wi, wj = w[i], w[j]
    denom = wi + wj + alpha
    valid = (length > 1e-12) & (wi + wj > 0)
    change = np.divide(edges.rest_lengths - length - alpha * multipliers,
                       denom, out=np.zeros_like(length), where=valid)
    multipliers += change
    correction = delta * (change / np.maximum(length, 1e-12))[:, None]
    p[i] += wi[:, None] * correction
    p[j] -= wj[:, None] * correction


class XPBDSolver:
    def __init__(self, mesh: ClothMesh):
        self.stretch = edge_batches(mesh.stretch)
        self.shear = edge_batches(mesh.shear)
        self.bend = edge_batches(mesh.bend)

    def substep(self, state: ParticleState, config: SimulationConfig, forces=None,
                *, stretch=True, shear=True, bend=True, floor=True, sphere: Sphere | None = None):
        floor_y = config.floor_y if floor else None
        if floor and sphere is not None and sphere.center[1] - sphere.radius <= floor_y:
            raise ValueError("Leave a positive gap between sphere and floor")
        contact = floor or sphere is not None
        if not stretch and not shear and not bend and not contact:
            predict_substep(state, config, forces)
            return
        before = state.positions.copy()
        predict_substep(state, config, forces)
        # Multipliers live for exactly one substep, across all sweeps.
        batches = []
        for active, edges, compliance in (
            (stretch, self.stretch, config.stretch_compliance),
            (shear, self.shear, config.shear_compliance),
            (bend, self.bend, config.bend_compliance),
        ):
            if active:
                alpha = compliance / config.dt**2
                batches.extend((e, alpha, np.zeros_like(e.rest_lengths)) for e in edges)
        for _ in range(config.iterations if batches else 1):
            for batch, alpha, multipliers in batches:
                project_batch(state, batch, alpha, multipliers)
            if contact:
                project_contacts(state, floor_y, sphere)
        state.velocities[:] = (state.positions - before) / config.dt
        if contact:
            resolve_velocity(state, floor_y, sphere)
