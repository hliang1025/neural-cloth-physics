# Neural Cloth Physics

Can a learned model keep cloth motion plausible after hundreds of steps on its own? This project will compare a fixed-mesh MLP and a message-passing GNN against an Extended Position-Based Dynamics (XPBD) cloth simulator.

**Status** | Project scaffold. Start with the [Phase 1 implementation plan](plan/phase-01-xpbd.md). The solver, datasets, weights and benchmarks are still to come.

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

Use Python 3.11 or newer. From the repository root in PowerShell, these optional commands keep the environment and pip cache on the project drive.

~~~powershell
$env:PIP_CACHE_DIR = Join-Path $PWD '.cache/pip'
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
~~~

The initial package targets NumPy and pytest. PyTorch will be added with the learning pipeline. Keep raw runs and large media local. Commit configurations, small summary tables, figure sources and instructions for reproducing published results.
