"""Static, frictionless particle contact against analytical distance fields."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sphere:
    center: tuple[float, float, float]
    radius: float

    def __post_init__(self):
        if len(self.center) != 3 or not np.isfinite(self.center).all():
            raise ValueError("Expected a finite XYZ center")
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Radius must be positive and finite")

    def distance(self, points):
        return np.linalg.norm(points - self.center, axis=1) - self.radius

    def normals(self, points):
        delta = points - self.center
        lengths = np.linalg.norm(delta, axis=1)
        # At the exact center every direction is equally near. Choose up.
        delta[lengths == 0] = (0., 1., 0.)
        return delta / np.where(lengths == 0, 1., lengths)[:, None]


def demo_sphere(floor_y, radius=.22):
    """Leave a small gap above the plane to avoid a degenerate contact wedge."""
    return Sphere((0., floor_y + radius + .02, -.25), radius)


def project_contacts(state, floor_y=None, sphere=None):
    p = state.positions
    free = state.inv_masses > 0
    if floor_y is not None:
        p[free, 1] = np.maximum(p[free, 1], floor_y)
    if sphere is not None:
        inside = free & (sphere.distance(p) < 0)
        if inside.any():
            p[inside] = sphere.center + sphere.radius * sphere.normals(p[inside])


def contact_masks(state, floor_y=None, sphere=None):
    p = state.positions
    free = state.inv_masses > 0
    floor = free & (p[:, 1] <= floor_y + 1e-10) if floor_y is not None else np.zeros_like(free)
    ball = free & (sphere.distance(p) <= 1e-10) if sphere is not None else np.zeros_like(free)
    return floor, ball


def resolve_velocity(state, floor_y=None, sphere=None):
    """Keep separating and tangential velocity. Suppress inward motion."""
    floor, ball = contact_masks(state, floor_y, sphere)
    v = state.velocities
    v[floor, 1] = np.maximum(v[floor, 1], 0.)
    if ball.any():
        n = sphere.normals(state.positions[ball])
        inward = np.minimum(np.sum(v[ball] * n, axis=1), 0.)
        v[ball] -= inward[:, None] * n
