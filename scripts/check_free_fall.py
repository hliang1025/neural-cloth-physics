"""Compare undamped free fall with continuous motion over 15 frames."""

from dataclasses import replace
from pathlib import Path

from neural_cloth.physics.config import SimulationConfig
from neural_cloth.physics.integrator import predict_substep
from neural_cloth.physics.mesh import initialize_cloth


def main():
    baseline = SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")
    frames = 15
    t = frames / baseline.fps
    exact = baseline.height + 0.5 * baseline.gravity_y * t**2
    print(f"Free fall at {t:g} s, exact height {exact:.9f} m")
    print("substeps,dt_s,height_m,velocity_m_s,absolute_error_mm")
    for count in (1, 2, 4, 8):
        config = replace(baseline, damping=0.0, substeps=count)
        _, state = initialize_cloth(config)
        for _ in range(frames * count):
            predict_substep(state, config)
        y = state.positions[config.grid_size, 1]
        vy = state.velocities[config.grid_size, 1]
        print(f"{count},{config.dt:.9f},{y:.9f},{vy:.6f},{1000*abs(y-exact):.6f}")


if __name__ == "__main__":
    main()
