# 1.3 - Particle dynamics and integration

[Predictor](../src/neural_cloth/physics/integrator.py) | [Tests](../tests/test_integrator.py) | [Concept index](README.md)

**Question.** How much position error comes from time integration alone, before solving any cloth constraints?

## Force and velocity update

For each free particle, let w be inverse mass in 1/kg, F the applied force in newtons excluding gravity, and g the gravity vector in m/s^2. The particle acceleration is g + w F. Equal applied forces accelerate a lighter particle more. Gravity alone produces equal acceleration for every free particle.

For substep duration h and damping rate gamma in 1/s, use

$$
v^* = (v_k + h(g+wF)) e^{-\gamma h}, \qquad
p^* = x_k + h v^*.
$$

This is velocity-first (semi-implicit) Euler with a separate exponential damping step. The exponential solves drag alone exactly. Applying it after the force impulse also damps the entire new impulse, an approximation when forces act continuously. Pins skip both updates and have zero velocity. Zero inverse mass alone would still leave the gravity term.

The predictor writes the provisional state in place. In Phase 1.4 the solver must save the old positions first, project the predictions, and reconstruct velocity from the corrected displacement divided by h. No floor or neighbor forces are active here.

## Free-fall convergence

Run `python scripts/check_free_fall.py` from the repository root. Start from rest at 0.7 m, disable damping, and compare at 15 frames (0.25 s), before the analytical floor crossing. The exact height is 0.3934375 m. Every run reached the analytical velocity of -2.4525 m/s to floating-point precision.

| Substeps/frame | h (s) | Height (m) | Absolute error (mm) |
| ---: | ---: | ---: | ---: |
| 1 | 1/60 | 0.373000000 | 20.437500 |
| 2 | 1/120 | 0.383218750 | 10.218750 |
| 4 | 1/240 | 0.388328125 | 5.109375 |
| 8 | 1/480 | 0.390882812 | 2.554688 |

With constant gravity, the velocity after step k is k h g. Summing the end velocities for N steps gives

$$
y_N=y_0+g_y h^2 N(N+1)/2, \qquad
y_N-y(t)=g_y t h/2, \quad t=Nh.
$$

The negative sign means the particle falls too far. Halving h halves the accumulated position error at fixed time. This is first-order convergence. Constraint iterations cannot refine the time integration of an isolated particle.

## Evidence and implications

All 11 integration cases passed (29 total). With gravity disabled the resting positions were unchanged after 1,200 substeps. Under load both pins stayed fixed over the same duration. Drag alone retained approximately 60.65% of initial speed after one second at both 60 and 240 updates/s. Tests also cover force scaling, update order and invalid force inputs.

A learned model trained on discrete trajectories can learn the timestep bias. Record h and the recording interval separately. A velocity change over four substeps is a different target from the change over one. Repeat the rest test with projection enabled before accepting the complete solver.
