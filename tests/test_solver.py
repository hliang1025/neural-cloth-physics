"""XPBD checks independent of the desktop controls."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from neural_cloth.physics.config import SimulationConfig
from neural_cloth.physics.mesh import EdgeGroup, initialize_cloth
from neural_cloth.physics.solver import XPBDSolver, edge_batches, max_strain, project_batch
from neural_cloth.physics.state import ParticleState


BASE = SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")


def test_unequal_mass_pair_accumulates_multiplier():
    state = ParticleState(np.array([[0., 0., 0.], [2., 0., 0.]]),
                          np.zeros((2, 3)), np.array([1., 3.]))
    edge = EdgeGroup(np.array([[0, 1]]), np.ones(1))
    lam = np.zeros(1)
    # C=1, scaled compliance=1, denominator=5. The second sweep is at equilibrium.
    for _ in range(2):
        project_batch(state, edge, 1., lam)
        np.testing.assert_allclose(lam, [-.2])
        np.testing.assert_allclose(state.positions[:, 0], [.2, 1.4])


def test_degenerate_pair_and_fixed_pair():
    p = np.zeros((4, 3))
    p[3, 0] = 2.
    state = ParticleState(p.copy(), np.zeros_like(p), np.array([1., 1., 0., 0.]))
    edges = EdgeGroup(np.array([[0, 1], [2, 3]]), np.ones(2))
    with np.errstate(all="raise"):
        project_batch(state, edges, 0., np.zeros(2))
    np.testing.assert_array_equal(state.positions, p)


def test_coloring_preserves_edges():
    mesh, _ = initialize_cloth(BASE)
    for group in (mesh.stretch, mesh.shear, mesh.bend):
        batches = edge_batches(group)
        for batch in batches:
            assert len(np.unique(batch.pairs)) == batch.pairs.size
        pairs = np.vstack([batch.pairs for batch in batches])
        assert sorted(map(tuple, pairs)) == sorted(map(tuple, group.pairs))


def test_zero_gravity_rest_and_velocity_reconstruction():
    config = replace(BASE, gravity_y=0.)
    mesh, state = initialize_cloth(config)
    solver = XPBDSolver(mesh)
    for _ in range(10):
        solver.substep(state, config)
    np.testing.assert_allclose(state.positions, mesh.rest_positions, atol=1e-9, rtol=0)
    before = state.positions.copy()
    forces = np.zeros_like(before)
    forces[1, 0] = 1.
    solver.substep(state, config, forces)
    assert state.positions[1, 0] > before[1, 0]
    np.testing.assert_allclose(state.velocities, (state.positions - before) / config.dt)


def test_baseline_release():
    mesh, state = initialize_cloth(BASE)
    solver = XPBDSolver(mesh)
    peak = 0.
    for _ in range(BASE.frames):
        for _ in range(BASE.substeps):
            solver.substep(state, BASE)
        assert np.isfinite(state.positions).all() and np.isfinite(state.velocities).all()
        np.testing.assert_array_equal(state.positions[mesh.pins], mesh.rest_positions[mesh.pins])
        assert not state.velocities[mesh.pins].any()
        peak = max(peak, max_strain(state.positions, mesh.stretch))
    assert 0 < peak < .05
