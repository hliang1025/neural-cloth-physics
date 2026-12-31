# Phase 1 - XPBD reference cloth

**Goal** | Produce one deterministic, replayable cloth trajectory with measurable physical residuals. Defer training and large dataset sweeps until this reference passes its tests.

## Proposed baseline

Use SI units, float64 and a Y-up world. Start with a horizontal 1 m square grid of 17 by 17 vertices at y = 0.7 m centered over the origin. Pin the two corners at minimum z. Use a frictionless floor at y = 0, gravity of -9.81 m/s^2 along Y and zero initial velocity. Optional static sphere contact is available. Self-contact is deferred.

Record 300 frames of motion at 60 Hz plus the initial state. Start with four substeps per frame and twelve solver sweeps per substep (raised from eight after the [Phase 1.4 comparison](../engineering_notebook/01-04-xpbd.md)). Set free particle masses to 0.2 kg divided by vertex count. Start with stretch, shear and bend distance compliances of 1e-6, 1e-5 and 1e-3 m/N respectively and damping of 0.5 per second. These are trial values. Record any changes in configs/phase01.toml.

## Implementation order

- [x] **Mesh** - Build row-major positions, triangle indices, inverse masses and unique undirected edges. Use nearest grid neighbors for stretch, both cell diagonals for shear and two-hop axial distances for approximate bending. This proxy penalizes folding through chord shortening and does not measure dihedral angles.
- [x] **Predictor** - Advance free particles with gravity, external force, exponential damping and semi-implicit Euler. Keep pins stationary.
- [x] **Phase 1.3b viewer** - Inspect unconstrained motion with camera controls, live parameters and geometry overlays.
- [x] **Stretch and shear solver** - Save positions before prediction. Reset one multiplier per constraint at the start of each substep and retain it across sweeps. For distance residual C = length - rest length use the update below. Skip degenerate directions safely and keep pin inverse masses zero.

      alpha = compliance / h**2
      delta_lambda = (-C - alpha * lambda_old) / (w_i + w_j + alpha)
      x_i += w_i * delta_lambda * n
      x_j -= w_j * delta_lambda * n

  Here n points from j to i. Accumulate the multiplier after each update. Use a deterministic constraint order.
- [x] **Bending** - Project axial two-hop distances after shear and compare chord error with RMS turning angle.
- [x] **Contact** - Project free vertices outside the floor and optional sphere after each sweep. Reconstruct velocity from corrected displacement over h. Remove inward normal velocity at contact and restore exact pinned states.
- [ ] **Recording** - Save data/trajectories/phase01.npz with positions and velocities [301,289,3], time [301], triangles, edge groups, rest lengths, inverse masses and gravity. Save adjacent JSON with schema version, seed, resolved settings, software versions and Git revision.
- [ ] **Diagnostics** - Export per-frame max and RMS relative length error by group, maximum penetration, pin drift and solver milliseconds to outputs/benchmarks/phase01.csv. Exclude file I/O and rendering. Plot the first, middle and final states with identical camera and axis limits.

## Acceptance checks

- [x] Verify 289 vertices, 512 triangles, 544 stretch edges, 512 shear edges and 510 bend edges. Check uniqueness and positive rest lengths.
- [x] The unconstrained predictor preserves rest without gravity. An isolated free particle matches semi-implicit Euler with damping disabled.
- [x] With projection enabled and gravity disabled the resting mesh stays within 1e-9 m of its initial state.
- [x] A stretched two-particle system matches the analytical single XPBD update.
- [x] A folded three-particle chain reduces its bend residual.
- [x] Across the baseline run all states remain finite, pin drift and penetration stay below 1e-9 m and at least one free vertex reaches the floor. Target peak stretch strain below 5%. Investigate failures with a sweep-count comparison before revising the target.
- [ ] Repeat on the same machine with identical settings and compare state arrays to 1e-10 absolute tolerance. Reload the archive and reproduce the residuals without rerunning the solver.

## Planned commands

These entry points will be implemented during Phase 1. Run from the root with the development environment active.

~~~powershell
python -m pytest -q
python scripts/run_reference.py --config configs/phase01.toml
python scripts/check_trajectory.py data/trajectories/phase01.npz
~~~

Close this phase with test results, baseline metrics, hardware details and a link to the replay preview. Freeze the trajectory schema before Phase 2.
