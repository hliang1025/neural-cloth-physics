# 1.1 - Baseline and units

**Question.** What must stay fixed for two motion predictors to be comparable?

The [baseline](../configs/phase01.toml) specifies a Y-up world with meters, kilograms and seconds. A 0.2 kg sheet begins 0.7 m above the floor. Gravity points along negative Y. Keep the settings fixed while positions and velocities evolve.

At 60 recorded frames per second and four substeps per frame, h = 1/240 s. Each of the eight planned solver sweeps refines one substep without advancing time. The eventual 300 frame transitions span 5 s and need 301 states including the initial condition.

**Evidence.** [Setup tests](../tests/test_setup.py) check duration, invalid settings, initial mass and independent buffers. These checks establish the initial conditions only. They say nothing yet about integration error or stability.
