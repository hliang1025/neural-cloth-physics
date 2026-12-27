"""Open the desktop inspector with the repository baseline."""

from pathlib import Path
import tkinter as tk

from neural_cloth.physics.config import SimulationConfig
from neural_cloth.viewer.desktop import Viewer


if __name__ == "__main__":
    config = SimulationConfig.load(Path(__file__).resolve().parents[1] / "configs/phase01.toml")
    root = tk.Tk()
    viewer = Viewer(root, config)
    root.mainloop()
