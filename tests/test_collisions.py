"""Analytical contact and coupled XPBD regression checks."""

from pathlib import Path

import numpy as np
import pytest

from neural_cloth.physics.collisions import (
    Sphere, contact_masks, demo_sphere, project_contacts, resolve_velocity,
)
from neural_cloth.physics.config import SimulationConfig
from neural_cloth.physics.mesh import initialize_cloth
from neural_cloth.physics.solver import XPBDSolver
from neural_cloth.physics.state import ParticleState


BASE = SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")


def test_floor_pins_slide_and_separation():
    state = ParticleState(np.zeros((3, 3)), np.array([[1., -2., 3.], [1., 2., 0.], [0., 0., 0.]]),
                          np.array([1., 1., 0.]))
    project_contacts(state, .5)
    resolve_velocity(state, .5)
    np.testing.assert_array_equal(state.positions[:, 1], [.5, .5, 0])
    np.testing.assert_array_equal(state.velocities, [[1, 0, 3], [1, 2, 0], [0, 0, 0]])


def test_sphere_normal_center_and_tangent():
    ball = Sphere((1., 2., 3.), 1.)
    state = ParticleState(np.array([[1.3, 2.4, 3.], [1., 2., 3.], [3., 2., 3.]]),
                          np.array([[-1.4, -.2, 2.], [0., -2., 0.], [-1., 0., 0.]]),
                          np.ones(3))
    project_contacts(state, sphere=ball)
    resolve_velocity(state, sphere=ball)
    np.testing.assert_allclose(state.positions, [[1.6, 2.8, 3], [1, 3, 3], [3, 2, 3]])
    np.testing.assert_allclose(state.velocities, [[-.8, .6, 2], [0, 0, 0], [-1, 0, 0]])


@pytest.mark.parametrize("floor", [False, True])
def test_unconnected_particle_contact(floor):
    mesh, state = initialize_cloth(BASE)
    state.positions[1, 1] = .001
    state.velocities[1, 1] = -1
    XPBDSolver(mesh).substep(state, BASE, stretch=False, shear=False, bend=False, floor=floor)
    if floor:
        assert state.positions[1, 1] == state.velocities[1, 1] == 0
    else:
        assert state.positions[1, 1] < 0


def test_combined_release():
    mesh, state = initialize_cloth(BASE)
    ball = demo_sphere(BASE.floor_y)
    solver = XPBDSolver(mesh)
    seen = np.zeros(2, dtype=bool)
    for _ in range(BASE.substeps * 35):
        solver.substep(state, BASE, sphere=ball)
        p = state.positions
        assert p[:, 1].min() >= BASE.floor_y
        assert ball.distance(p).min() >= -1e-9
        np.testing.assert_array_equal(p[mesh.pins], mesh.rest_positions[mesh.pins])
        floor, sphere = contact_masks(state, BASE.floor_y, ball)
        seen |= [floor.any(), sphere.any()]
        assert (state.velocities[floor, 1] >= 0).all()
        vn = np.sum(state.velocities[sphere] * ball.normals(p[sphere]), axis=1)
        assert (vn >= -1e-10).all()
    assert seen.all()


def test_invalid_obstacles():
    with pytest.raises(ValueError):
        Sphere((0., 0., 0.), 0.)
    mesh, state = initialize_cloth(BASE)
    with pytest.raises(ValueError):
        XPBDSolver(mesh).substep(state, BASE, sphere=Sphere((0., 0., 0.), .5))
