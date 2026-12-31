"""Bending proxy tests using a three-particle chain and the full solver."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neural_cloth.physics.config import SimulationConfig
from neural_cloth.physics.mesh import ClothMesh, EdgeGroup, initialize_cloth
from neural_cloth.physics.solver import XPBDSolver, max_strain, rms_turn_degrees
from neural_cloth.physics.state import ParticleState


BASE = SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")
BEND = EdgeGroup(np.array([[0, 2]]), np.array([2.]))


def folded_chain(compliance, enabled):
    rest = np.array([[-1., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
    stretch = EdgeGroup(np.array([[0, 1], [1, 2]]), np.ones(2))
    empty = EdgeGroup(np.empty((0, 2), dtype=int), np.empty(0))
    mesh = ClothMesh(rest, np.empty((0, 3), dtype=int), stretch, empty, BEND, np.array([0]))
    folded = rest.copy()
    folded[2] = [0., 1., 0.]
    state = ParticleState(folded, np.zeros_like(rest), np.array([0., 1., 1.]))
    cfg = replace(BASE, gravity_y=0., bend_compliance=compliance)
    XPBDSolver(mesh).substep(state, cfg, bend=enabled, floor=False)
    np.testing.assert_array_equal(state.positions[0], rest[0])
    return max_strain(state.positions, BEND), rms_turn_degrees(state.positions, BEND)


def test_right_angle_fold():
    off = folded_chain(0., False)
    soft = folded_chain(1e-3, True)
    rigid = folded_chain(0., True)
    assert off == pytest.approx((1 - np.sqrt(2)/2, 90.))
    for a, b, c in zip(rigid, soft, off):
        assert 0 <= a < b < c


def test_chord_error_is_not_angle():
    straight = np.array([[0., 0., 0.], [1., 0., 0.], [2.2, 0., 0.]])
    assert max_strain(straight, BEND) == pytest.approx(.1)
    assert rms_turn_degrees(straight, BEND) == 0.


def test_minimal_grid_no_bend_pairs():
    cfg = replace(BASE, grid_size=2)
    mesh, state = initialize_cloth(cfg)
    XPBDSolver(mesh).substep(state, cfg)
    assert np.isfinite(state.positions).all()
    assert rms_turn_degrees(state.positions, mesh.bend) == 0.
