# Engineering notebook

[1.1 - Baseline and units](01-01-baseline.md) | [1.2 - Cloth mesh](01-02-mesh.md) | [1.3 - Particle dynamics](01-03-integration.md) | [1.3b - Viewer](01-03b-viewer.md) | [1.4 - XPBD](01-04-xpbd.md) | [1.5 - Bending](01-05-bending.md) | [1.6 - Contact](01-06-contact.md)

Each entry records a design question, the chosen model, checks and limitations. Update the index and evidence with each implementation milestone.

## Concept and algorithm index

| Field | Concept | Where it enters | Status |
| --- | --- | --- | --- |
| Geometry | Uniform sampling, row-major indexing | [Rest grid](01-02-mesh.md#rest-grid) | Implemented |
| Geometry | Triangulation, winding, cross product | [Surface](01-02-mesh.md#surface) | Implemented |
| Geometry | Undirected graph, axial and diagonal neighborhoods | [Constraint graph](01-02-mesh.md#constraint-graph) | Implemented |
| Geometry | Orthographic projection, depth sorting and normal shading | [Viewer](01-03b-viewer.md) | Implemented |
| Physics | Mass lumping, inverse mass, fixed boundary conditions | [Pins](01-02-mesh.md#pins) | Implemented |
| Physics | Rest length, strain, chord approximation to bending | [Constraint graph](01-02-mesh.md#constraint-graph) | Implemented |
| Geometry | Chord shortening and RMS turning angle | [Turn metric](01-05-bending.md#independently-measuring-the-turn) | Measured |
| Physics | Two-hop XPBD bending proxy | [Bending model](01-05-bending.md#model) | Implemented |
| Physics | Newton's second law, semi-implicit Euler, exponential damping | [Predictor](01-03-integration.md#force-and-velocity-update) | Implemented |
| Physics | First-order timestep convergence | [Free fall](01-03-integration.md#free-fall-convergence) | Measured |
| ML | Timestep bias in trajectory targets | [Learning implications](01-03-integration.md#evidence-and-implications) | Documented |
| Physics | XPBD multipliers, compliance and velocity reconstruction | [Projection](01-04-xpbd.md#constraint-projection) | Implemented |
| Geometry | Edge coloring and grouped Gauss-Seidel updates | [Ordering](01-04-xpbd.md#ordering-and-feedback) | Implemented |
| Geometry | Analytical signed distance and gradients | [Projection](01-06-contact.md#signed-distance-and-projection) | Implemented |
| Physics | Unilateral contact, frictionless sliding | [Velocity](01-06-contact.md#sliding-and-velocity) | Implemented |
| ML | Obstacle features and learned SDF comparison | [Extensions](01-06-contact.md#scope-and-learning-implications) | Proposed |
| ML | Node and edge features, bidirectional message passing | [Learning implications](01-02-mesh.md#learning-implications) | Planned |
| ML | Trajectory splitting, velocity residual prediction, autoregressive drift | [Experiment](../README.md#experiment) | Planned |
