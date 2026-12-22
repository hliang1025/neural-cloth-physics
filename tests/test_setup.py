from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neural_cloth.physics.config import SimulationConfig
from neural_cloth.physics.state import ParticleState


@pytest.fixture
def config():
    return SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")


def test_baseline(config):
    assert config.dt == pytest.approx(1 / 240)
    assert config.frames * config.substeps * config.dt == pytest.approx(5)


@pytest.mark.parametrize("change", [
    {"grid_size": 1}, {"substeps": 0}, {"fps": 1.5}, {"total_mass": 0},
    {"bend_compliance": -1}, {"gravity_y": float("nan")}, {"height": -1},
])
def test_invalid_settings(config, change):
    with pytest.raises(ValueError):
        replace(config, **change)


def test_initial_buffers(config):
    a = ParticleState.allocate(config)
    b = ParticleState.allocate(config)
    assert a.positions.shape == a.velocities.shape == (289, 3)
    assert a.inv_masses.shape == (289,)
    assert a.positions.dtype == np.float64
    assert (1 / a.inv_masses).sum() == pytest.approx(config.total_mass)
    a.positions[0, 0] = 1
    assert not b.positions.any()
    assert not a.velocities.any()
