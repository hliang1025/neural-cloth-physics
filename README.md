# Neural Cloth Physics

Can a learned model keep cloth motion plausible after hundreds of steps on its own? This project will compare a fixed-mesh MLP and a message-passing GNN against an Extended Position-Based Dynamics (XPBD) cloth simulator.

**Status** | Phase 1.6 complete. The desktop viewer runs XPBD stretch, shear, bending and frictionless particle contact. See the [engineering notebook](engineering_notebook/README.md). Start with the [Phase 1 implementation plan](plan/phase-01-xpbd.md). The full reference solver, datasets, weights and benchmarks are still to come.

## Run the motion inspector

From the repository root in PowerShell with the environment below installed, run

~~~powershell
& "$HOME\.venvs\neural-cloth-physics\Scripts\python.exe" .\scripts\viewer.py
~~~

Requires Python with Tk support. Play starts at quarter speed. Uncheck 0.25x for full speed. Step advances one recorded frame. Reset restores the sheet and keeps your sliders. Drag to orbit, right-drag to pan, scroll to zoom and use Fit view to frame the current scene once. The default fixed camera keeps both pins still. Enable Auto-fit to follow the whole fall, or Ghost mesh to compare with the initial positions. The ground grid and XYZ compass are visual guides.

**Floor** starts enabled. **Sphere** adds a static obstacle. Blue dots mark floor contact and pink dots mark sphere contact. Changing either switch or the sphere radius resets playback. The ground grid toggle changes only the drawing. Try the 0.22 m sphere with 4 then 8 substeps, resetting before each run. See the [contact measurements](engineering_notebook/01-06-contact.md) or run **python scripts/check_contacts.py**.

For the earlier free-fall, stretch and bending comparisons below, disable both Floor and Sphere.

The top **Stretch**, **Shear** and **Bend** switches enable physical constraints. Their menus select compliance in m/N. Larger values allow more deformation. Changes to these controls or **Sweeps** reset playback. Sidebar overlays change only the drawing. Disable all three physical constraints to reproduce the [free-fall viewer](engineering_notebook/01-03b-viewer.md).

Compare **Bend** on and off over 300 frames. Sidebar **Bend links** only draws the chords. Run **python scripts/check_bending.py** for the [four bending trials](engineering_notebook/01-05-bending.md).

For Phase 1.4 comparisons, disable Bend. Try 1 versus 12 sweeps, then disable shear alone at 12 sweeps. Compare peak strains after 300 frames. Run **python scripts/check_xpbd.py** for the [six measured cases](engineering_notebook/01-04-xpbd.md).

## Experiment

1. Simulate a pinned cloth under gravity with stretch, bend, damping and contact constraints. Record particle states, topology, material parameters and external forces.
2. Split by complete trajectory before fitting normalization statistics. Reserve separate tests for unseen material settings.
3. Train both models to predict velocity changes. Evaluate with reference inputs for one step, then feed each prediction back into the model for a full rollout.
4. Replay synchronized runs side by side. Report position RMSE, edge strain, bending residuals, penetration and time to instability over the same horizons.
5. Compare latency at similar accuracy on the same hardware. Include graph preparation and any constraint correction. Report rendering separately and distinguish pure neural runs from hybrid runs.

## Roadmap

| Phase | Deliverable |
| --- | --- |
| [1](plan/phase-01-xpbd.md) | Tested XPBD reference and one reproducible trajectory |
| 2 | Seeded trajectory generator, split manifests and replay |
| 3 | Fixed-grid MLP and one-step evaluation |
| 4 | GNN with mesh edge features and message passing |
| 5 | Autoregressive benchmarks, synchronized viewer and research report |

See [future research](plan/future-improvements.md) and the [Jupyter training workflow](notebooks/README.md).

## Working tree

| Path | Purpose |
| --- | --- |
| src/neural_cloth/physics | Mesh, constraints, integration and collisions |
| src/neural_cloth/data | Serialization and dataset loading |
| src/neural_cloth/models, training | Neural architectures and optimization |
| src/neural_cloth/evaluation, viewer | Metrics, timing and playback |
| configs, scripts, tests | Experiment settings, entry points and checks |
| data/trajectories, checkpoints | Local generated data and model weights |
| outputs/benchmarks | Selected metrics and run manifests |
| [outputs/creative](outputs/creative) | Animation studies, renders and demos |
| [outputs/papers](outputs/papers) | LaTeX manuscripts, references and figures |

## Local setup

Use Python 3.11 or newer. From the repository root in PowerShell, run the first three commands once. The editable install loads code directly from src/.

~~~powershell
$python = "$HOME\.venvs\neural-cloth-physics\Scripts\python.exe"
python -m venv "$HOME\.venvs\neural-cloth-physics"
& $python -m pip install -e '.[dev]'
& $python -m pytest -q
~~~

The [baseline](configs/phase01.toml) uses SI units. Each frame contains four physics updates at 1/240 second each. The mesh initializer returns the rest surface and a separate particle state with two pinned corners.

~~~python
from neural_cloth.physics.config import SimulationConfig
from neural_cloth.physics.mesh import initialize_cloth

mesh, state = initialize_cloth(SimulationConfig.load('configs/phase01.toml'))
print(mesh.triangles.shape, mesh.pins)  # (512, 3) [ 0 16]
~~~

Run the [free-fall comparison](engineering_notebook/01-03-integration.md) from the repository root with the environment active.

~~~powershell
python scripts/check_free_fall.py
~~~

## GitHub savepoints

Use a tested commit on main as the savepoint for each completed subphase. Keep source, tests, configurations and selected final results. Remove obsolete temporary files from each savepoint before pushing. Keep disposable runs, scratch exports and intermediate checkpoints out of Git. Preserve inputs needed to reproduce retained results.
