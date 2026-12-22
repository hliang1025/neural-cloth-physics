"""Check mesh topology independently of the construction slices."""

from collections import Counter
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from neural_cloth.physics.config import SimulationConfig
from neural_cloth.physics.mesh import build_mesh, initialize_cloth


BASE = SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")


def test_baseline_counts():
    mesh = build_mesh(BASE)
    assert mesh.rest_positions.shape == (289, 3)
    assert mesh.triangles.shape == (512, 3)
    groups = mesh.stretch, mesh.shear, mesh.bend
    assert [len(group.pairs) for group in groups] == [544, 512, 510]


@pytest.mark.parametrize("n", [2, 3, 6, 17])
def test_edges_by_grid_separation(n):
    config = replace(BASE, grid_size=n, side_length=1.7)
    mesh = build_mesh(config)
    expected = {(0, 1): set(), (1, 1): set(), (0, 2): set()}
    for i, j in combinations(range(n*n), 2):
        r, c = divmod(i, n)
        s, d = divmod(j, n)
        delta = tuple(sorted((abs(r-s), abs(c-d))))
        if delta in expected:
            expected[delta].add((i, j))

    for delta, group in zip(expected, (mesh.stretch, mesh.shear, mesh.bend)):
        assert group.pairs.shape == (len(expected[delta]), 2)
        assert set(map(tuple, group.pairs)) == expected[delta]
        assert group.rest_lengths.shape == (len(group.pairs),)
        spacing = config.side_length / (n-1)
        np.testing.assert_allclose(group.rest_lengths, spacing * np.hypot(*delta))
        assert np.all(group.rest_lengths > 0)


@pytest.mark.parametrize("n", [2, 4, 17])
def test_surface(n):
    config = replace(BASE, grid_size=n, side_length=2.3, height=1.1)
    mesh = build_mesh(config)
    p, faces = mesh.rest_positions, mesh.triangles
    axis = np.linspace(-1.15, 1.15, n)
    np.testing.assert_allclose(p, [(x, 1.1, z) for z in axis for x in axis])
    assert faces.shape == (2*(n-1)**2, 3)
    assert faces.min() == 0 and faces.max() == n*n-1
    a, b, c = p[faces].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    assert np.all(normals[:, 1] > 0)
    assert normals[:, 1].sum() / 2 == pytest.approx(config.side_length**2)
    # A disk has one incident face per boundary edge and two per interior edge.
    counts = Counter(tuple(sorted(e)) for face in faces for e in combinations(face, 2))
    assert set(counts.values()) <= {1, 2}
    assert sum(v == 1 for v in counts.values()) == 4*(n-1)
    assert len(p) - len(counts) + len(faces) == 1


def test_initial_state_and_rest_geometry():
    mesh, state = initialize_cloth(BASE)
    np.testing.assert_array_equal(mesh.pins, [0, 16])
    np.testing.assert_allclose(state.positions[mesh.pins], [[-.5, .7, -.5], [.5, .7, -.5]])
    np.testing.assert_array_equal(np.flatnonzero(state.inv_masses == 0), mesh.pins)
    free = np.ones(289, dtype=bool)
    free[mesh.pins] = False
    np.testing.assert_allclose(state.inv_masses[free], 289 / BASE.total_mass)
    assert not state.velocities.any()
    np.testing.assert_array_equal(state.positions, mesh.rest_positions)
    state.positions[1, 1] -= .1
    assert mesh.rest_positions[1, 1] == BASE.height
    assert mesh.stretch.rest_lengths[0] == .0625
