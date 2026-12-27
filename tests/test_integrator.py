from dataclasses import replace
from math import exp
from pathlib import Path

import numpy as np
import pytest

from neural_cloth.physics.config import SimulationConfig
from neural_cloth.physics.integrator import predict_substep
from neural_cloth.physics.mesh import initialize_cloth
from neural_cloth.physics.state import ParticleState


BASE = SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")


def test_zero_gravity_rest():
    cfg = replace(BASE, gravity_y=0.0)
    mesh, state = initialize_cloth(cfg)
    for _ in range(cfg.frames * cfg.substeps):
        predict_substep(state, cfg)
    np.testing.assert_array_equal(state.positions, mesh.rest_positions)
    assert not state.velocities.any()


@pytest.mark.parametrize("substeps", [1, 2, 4, 8])
def test_isolated_free_fall(substeps):
    cfg = replace(BASE, damping=0.0, substeps=substeps)
    state = ParticleState(np.array([[0., cfg.height, 0.]]), np.zeros((1, 3)), np.ones(1))
    steps = 15 * substeps
    for _ in range(steps):
        predict_substep(state, cfg)
    t = 15 / cfg.fps
    exact = cfg.height + 0.5 * cfg.gravity_y * t**2
    bias = 0.5 * cfg.gravity_y * t * cfg.dt
    assert state.positions[0, 1] - exact == pytest.approx(bias, abs=1e-14)
    assert state.velocities[0, 1] == pytest.approx(cfg.gravity_y * t, abs=1e-14)


def test_force_mass_scaling_and_damping_order():
    mesh, state = initialize_cloth(BASE)
    state.inv_masses[1:3] = [1., 2.]
    state.velocities[1:3] = [1., 0., -1.]
    forces = np.full_like(state.positions, [3., 2., -4.])
    predict_substep(state, BASE, forces)
    h = BASE.dt
    acceleration = np.array([[3., 2. + BASE.gravity_y, -4.],
                             [6., 4. + BASE.gravity_y, -8.]])
    velocity = ([1., 0., -1.] + h * acceleration) * exp(-BASE.damping * h)
    np.testing.assert_allclose(state.velocities[1:3], velocity, rtol=1e-13)
    np.testing.assert_allclose(state.positions[1:3], mesh.rest_positions[1:3] + h * velocity)


def test_stationary_pins_under_load():
    mesh, state = initialize_cloth(BASE)
    state.velocities[mesh.pins] = 3.
    forces = np.ones_like(state.positions)
    for _ in range(BASE.frames * BASE.substeps):
        predict_substep(state, BASE, forces)
    np.testing.assert_array_equal(state.positions[mesh.pins], mesh.rest_positions[mesh.pins])
    assert not state.velocities[mesh.pins].any()


@pytest.mark.parametrize("substeps", [1, 4])
def test_drag_only_after_one_second(substeps):
    cfg = replace(BASE, gravity_y=0., substeps=substeps)
    _, state = initialize_cloth(cfg)
    state.velocities[1] = [1., -2., 3.]
    for _ in range(cfg.fps * substeps):
        predict_substep(state, cfg)
    np.testing.assert_allclose(state.velocities[1], np.array([1., -2., 3.]) * exp(-cfg.damping))


@pytest.mark.parametrize("force", [np.zeros(3), np.full((289, 3), np.nan)])
def test_invalid_force_leaves_state_unchanged(force):
    mesh, state = initialize_cloth(BASE)
    with pytest.raises(ValueError):
        predict_substep(state, BASE, force)
    np.testing.assert_array_equal(state.positions, mesh.rest_positions)
    assert not state.velocities.any()
