"""Immutable settings for one square cloth experiment."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class SimulationConfig:
    grid_size: int
    side_length: float
    height: float
    total_mass: float
    gravity_y: float
    floor_y: float
    damping: float
    fps: int
    frames: int
    substeps: int
    iterations: int
    stretch_compliance: float
    shear_compliance: float
    bend_compliance: float

    @classmethod
    def load(cls, path: str | Path):
        with Path(path).open("rb") as source:
            return cls(**tomllib.load(source))

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is int:
                minimum = 2 if field.name == "grid_size" else 1
                if type(value) is not int or value < minimum:
                    raise ValueError(f"{field.name} requires an integer >= {minimum}")
            elif type(value) not in (float, int) or not isfinite(value):
                raise ValueError(f"{field.name} must be finite")
        if self.side_length <= 0 or self.total_mass <= 0:
            raise ValueError("Length and mass must be positive")
        if self.height < self.floor_y:
            raise ValueError("Initial cloth must be at or above the floor")
        if min(self.damping, self.stretch_compliance, self.shear_compliance,
               self.bend_compliance) < 0:
            raise ValueError("Damping and compliance must be nonnegative")

    @property
    def dt(self) -> float:
        """Duration of a physics substep in seconds."""
        return 1 / (self.fps * self.substeps)
