# Engineering notebook

[1.1 - Baseline and units](01-01-baseline.md) | [1.2 - Cloth mesh](01-02-mesh.md) | [1.3 - Particle dynamics](01-03-integration.md) | [1.3b - Viewer](01-03b-viewer.md)

Each entry records a design question, the chosen model, checks and limitations. Update the index and evidence with each implementation milestone.

## Concept and algorithm index

| Field | Concept | Where it enters | Status |
| --- | --- | --- | --- |
| Geometry | Uniform sampling, row-major indexing | [Rest grid](01-02-mesh.md#rest-grid) | Implemented |
| Geometry | Triangulation, winding, cross product | [Surface](01-02-mesh.md#surface) | Implemented |
| Geometry | Undirected graph, axial and diagonal neighborhoods | [Constraint graph](01-02-mesh.md#constraint-graph) | Implemented |
| Geometry | Orthographic projection, depth sorting and normal shading | [Viewer](01-03b-viewer.md) | Implemented |
| Physics | Mass lumping, inverse mass, fixed boundary conditions | [Pins](01-02-mesh.md#pins) | Implemented |
| Physics | Rest length, strain, chord approximation to bending | [Constraint graph](01-02-mesh.md#constraint-graph) | Rest geometry only |
| Physics | Newton's second law, semi-implicit Euler, exponential damping | [Predictor](01-03-integration.md#force-and-velocity-update) | Implemented |
| Physics | First-order timestep convergence | [Free fall](01-03-integration.md#free-fall-convergence) | Measured |
| ML | Timestep bias in trajectory targets | [Learning implications](01-03-integration.md#evidence-and-implications) | Documented |
| Physics | XPBD compliance and contact | [Solver plan](../plan/phase-01-xpbd.md) | Planned |
| ML | Node and edge features, bidirectional message passing | [Learning implications](01-02-mesh.md#learning-implications) | Planned |
| ML | Trajectory splitting, velocity residual prediction, autoregressive drift | [Experiment](../README.md#experiment) | Planned |
