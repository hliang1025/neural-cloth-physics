"""Check viewer transport and camera without opening a desktop window."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neural_cloth.physics.config import SimulationConfig
from neural_cloth.viewer.desktop import Playback, ground_grid, project


BASE = SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")


def test_step_and_reset():
    sim = Playback(replace(BASE, damping=0.0))
    sim.stretch = sim.shear = sim.bend = sim.floor = False
    for _ in range(15):
        sim.advance()
    assert sim.state.positions[144, 1] == pytest.approx(0.388328125)
    sim.reset()
    assert sim.frame == 0 and not sim.running
    np.testing.assert_array_equal(sim.state.positions, sim.mesh.rest_positions)
    assert not sim.state.velocities.any()


def test_stop_at_frame_limit():
    sim = Playback(replace(BASE, frames=2))
    sim.running = True
    sim.advance()
    sim.advance()
    assert not sim.running
    end = sim.state.positions.copy()
    sim.advance()
    assert sim.frame == 2
    np.testing.assert_array_equal(sim.state.positions, end)


def test_camera_fit_zoom_and_pan():
    sim = Playback(BASE)
    sim.stretch = sim.shear = sim.bend = sim.floor = False
    for _ in range(BASE.frames):
        sim.advance()
    points = sim.state.positions
    xy, _, scale = project(points, 800, 600, -.42, .58, 1, [0, 0])
    assert np.all(xy >= 0) and np.all(xy <= [800, 600])
    moved, _, scale2 = project(points, 800, 600, -.42, .58, 2, [7, 8])
    np.testing.assert_allclose(moved, (xy - [400, 300])*2 + [407, 308])
    assert scale2 == pytest.approx(2 * scale)


def test_fixed_camera_separates_world_motion_from_framing():
    sim = Playback(BASE)
    sim.stretch = sim.shear = sim.bend = sim.floor = False
    grid = ground_grid(BASE)
    assert np.all(grid[:, 1] == BASE.floor_y)
    home = np.vstack((sim.mesh.rest_positions, grid))

    def screen():
        return project(sim.state.positions, 800, 600, -.42, .58, 1, [0, 0], home)

    start, _, scale = screen()
    for _ in range(15):
        sim.advance()
    end, _, final_scale = screen()
    assert final_scale == scale
    pins = sim.mesh.pins
    np.testing.assert_array_equal(end[pins], start[pins])
    free = sim.state.inv_masses > 0
    assert np.all(end[free, 1] > start[free, 1])
    np.testing.assert_array_equal(end[free, 0], start[free, 0])
