# 1.5 - Bending resistance from two-hop distances

[Solver](../src/neural_cloth/physics/solver.py) | [Chain tests](../tests/test_bending.py) | [Release comparison](../scripts/check_bending.py)

**Question.** Can the existing XPBD distance solver reduce sharp folds? How much apparent improvement is due to changes in length?

## Model

For consecutive vertices A, B and C along a grid row or column, project the end-to-end distance AC toward its original length. There are 510 such chords in the baseline, each initially 0.125 m. Each sweep now processes stretch, shear and then bend with separate accumulated multipliers. The [XPBD update](01-04-xpbd.md#constraint-projection) is unchanged. The nominal bend compliance is 0.001 m/N.

For equal adjacent lengths s and turning angle theta (zero when straight), the chord length is

$$
L = 2s\cos(\theta/2), \qquad 2s-L \approx s\theta^2/4.
$$

The restoring effect is weak near flatness. Stretch and in-plane turns also change the chord. This model cannot distinguish fold signs or represent a prescribed dihedral angle. A perfectly collapsed chord has no unique direction and is skipped by projection.

## Independently measuring the turn

For successive segment vectors u = B - A and v = C - B, compute the unsigned change of direction with atan2 of the cross product magnitude and dot product. Exclude zero-length segments. Compute the root mean square of the angles across all valid triples in a frame. This gives sharper turns more weight. A sheet can swing as a whole without changing this metric. It includes in-plane turning and depends on grid resolution.

The viewer shows the highest per-frame RMS turn observed since reset. Chord is the largest absolute relative length error over all two-hop pairs and frames. The maxima can occur on different frames. The viewer measures both even when Bend is disabled.

## Evidence

An isolated chain with two unit segments folded through 90 degrees has a chord of sqrt(2) and an initial 29.29% length deficit. With gravity disabled, one substep reduced both the deficit and turning angle while leaving the first endpoint pinned. A separate straight chain with 10% chord error measured zero turn.

Run **python scripts/check_bending.py** from the repository root with the project environment. Each run starts from the same pinned horizontal sheet and samples 300 frame endpoints with four substeps, twelve sweeps, stretch and shear enabled.

| Bend compliance (m/N) | Peak stretch | Peak chord error | Peak RMS turn |
| --- | ---: | ---: | ---: |
| Disabled | 4.581% | 18.101% | 7.82 degrees |
| 0.01 | 3.769% | 2.451% | 5.12 degrees |
| 0.001 (default) | 3.246% | 1.770% | 4.93 degrees |
| 0 | 3.588% | 2.280% | 4.91 degrees |

The default met the stretch target and reduced both turn and chord error relative to the disabled run. Zero compliance did not minimize all errors. With a finite sweep budget the constraints interact, and each setting produces a different trajectory. This experiment does not establish a universal stiffness ranking.

In the viewer, use the top Bend switch for physics and the sidebar Bend links for the drawing. Compare the same frame with a low camera angle and shaded surface. The ground remains a guide until Phase 1.6.

## Learning implications

Two-hop edges give a message-passing model direct access to chord deformation. Include the edge family and compliance in the inputs. Compare against a model with only adjacent edges at the same mesh resolution. Evaluate turn separately from length error to avoid rewarding a model solely for keeping chords close to rest.

See the [proposed dihedral-angle bending experiment](../plan/future-improvements.md#dihedral-angle-bending).
