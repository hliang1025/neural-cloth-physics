# 1.3b - Motion inspector

[Viewer](../src/neural_cloth/viewer/desktop.py) | [Launch instructions](../README.md#run-the-motion-inspector)

For these historical experiments in Phase 1.4, turn off both physical constraints above the viewport. Velocity arrows now include all three projected components.

**Question.** Can we distinguish motion caused by gravity from apparent motion caused by the camera or topology?

## Camera and layers

Rotate the particle coordinates into a camera basis and retain two axes for orthographic projection. Equal world lengths parallel to the image plane have equal screen lengths at any depth. The fixed view uses the initial cloth and ground grid for its bounds. For a fixed window and camera, a vertical drop d moves the screen point down by scale times d times cos(pitch). The original automatic framing changed both scale and center as particles fell, making the pins appear to rise.

Fit view takes a snapshot of current bounds. Auto-fit updates them continuously and can shrink the sheet. Turning it off freezes that framing. Reset returns the bounds to the initial scene. The XYZ compass rotates with the camera. Ground grid marks the configured floor height and Ghost mesh draws the rest geometry. Both share the live projection.

Desktop checks at frames 0, 15, 30, 60 and 300 found identical pin, ghost and grid screen coordinates in fixed mode. The free particles leave the viewport during unconstrained fall. Read center Y for physical height.

The shaded layer sorts faces by mean depth and shades both sides using the absolute normal-light dot product. This approximate ordering can fail on intersecting triangles. Particles and links draw over the surface for inspection. The velocity overlay samples every fourth vertex and shows the projected vertical displacement at current speed over 0.1 s. Only vertical forces are exposed.

## Experiments

1. Reset, set damping to zero and leave gravity at -9.81. Step 15 frames. The measured center height was 0.388 m, matching the rounded [free-fall result](01-03-integration.md). The two gold pins stay at their initial world positions.
2. Hide wireframe and show particles alone. All free points fall together. Turn on shear, bend or surface to see the same positions connected. Lines stretching to the pins show the lack of constraint forces.
3. Reset and set gravity to zero before playing. The sheet stays still. Changing gravity mid-flight preserves existing momentum. Reset clears velocity but keeps the sliders.

Playback starts paused. Quarter speed schedules fewer frames per wall-clock second while preserving the physics timestep. Slow rendering can lower achieved FPS. One frame always advances 1/60 simulated second at the baseline frame rate. Replay starts a new run after 300 frames. There is no contact, projection or saved trajectory playback yet.
