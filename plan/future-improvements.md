# Future improvements

## Dihedral-angle bending

**Status** | Proposed extension after the Phase 1 reference is validated. Keep the [two-hop baseline](../engineering_notebook/01-05-bending.md) available for comparisons.

**Question** | Can an angle constraint resist out-of-plane folding without reacting to pure in-plane stretch?

1. Build a hinge for each interior edge from its two incident triangles and their four vertices. Use consistent winding. Skip boundary edges and guard against degenerate triangles.
2. Measure the signed angle between face normals around the oriented edge. Store the rest angle and use the wrapped angle difference as the XPBD residual. Derive the four position gradients and check them against finite differences away from singularities.
3. Keep separate compliance settings for angular and distance constraints. Calibrate both on a common fold test before comparing releases. Their numerical compliance values have different units.
4. Verify flat rest, in-plane stretch, rigid rotation, opposite fold signs and pin stability. Compare identical release conditions and meshes. Report fold-angle error, stretch strain, stability and time per frame at comparable accuracy.

**ML follow-up** | Compare a GNN using relative positions and lengths against one with added normals and dihedral features. Keep splits, training budget and evaluation horizons fixed. Measure held-out rollout error and inference cost including feature construction.
