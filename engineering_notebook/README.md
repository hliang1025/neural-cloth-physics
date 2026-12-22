# Engineering notebook

[1.1 - Baseline and units](01-01-baseline.md) | [1.2 - Cloth mesh](01-02-mesh.md)

Each entry records a design question, the chosen model, checks and limitations. Update the index and evidence with each implementation milestone.

## Concept and algorithm index

| Field | Concept | Where it enters | Status |
| --- | --- | --- | --- |
| Geometry | Uniform sampling, row-major indexing | [Rest grid](01-02-mesh.md#rest-grid) | Implemented |
| Geometry | Triangulation, winding, cross product | [Surface](01-02-mesh.md#surface) | Implemented |
| Geometry | Undirected graph, axial and diagonal neighborhoods | [Constraint graph](01-02-mesh.md#constraint-graph) | Implemented |
| Physics | Mass lumping, inverse mass, fixed boundary conditions | [Pins](01-02-mesh.md#pins) | Implemented |
| Physics | Rest length, strain, chord approximation to bending | [Constraint graph](01-02-mesh.md#constraint-graph) | Rest geometry only |
| Physics | Semi-implicit Euler, damping, XPBD compliance and contact | [Solver plan](../plan/phase-01-xpbd.md) | Planned |
| ML | Node and edge features, bidirectional message passing | [Learning implications](01-02-mesh.md#learning-implications) | Planned |
| ML | Trajectory splitting, velocity residual prediction, autoregressive drift | [Experiment](../README.md#experiment) | Planned |
