# 1.6 - Floor and sphere contact

[Contact implementation](../src/neural_cloth/physics/collisions.py) | [Tests](../tests/test_collisions.py) | [Release experiment](../scripts/check_contacts.py)

**Question.** Can free particles stay outside both obstacles while preserving sliding motion and the two pins?

## Signed distance and projection

A distance constraint on an edge pulls or pushes toward a target. Contact is unilateral. A positive gap is allowed, so only negative signed distance triggers a correction. For a horizontal plane at height b and a sphere centered at c with radius R,

$$
\phi_f(p)=p_y-b, \qquad \phi_s(p)=\|p-c\|-R.
$$

The gradient is the outward unit normal. Use +Y for the plane and the normalized vector from center to particle for the sphere. At the exact center the gradient is undefined, so use +Y as a deterministic fallback. Project a penetrating free particle using

$$
p' = p - \min(0,\phi(p)) n.
$$

Each XPBD sweep processes stretch, shear and bend before contact. A later structural correction could otherwise push a particle back through the surface. Pins are excluded. The sphere stays entirely above the floor, allowing both projections to remain valid.

## Sliding and velocity

Reconstruct velocity from the corrected displacement over the substep. At a touching particle remove the inward normal component.

$$
v' = v - \min(0,v\cdot n)n.
$$

This contact rule has zero restitution and zero friction. Tangential motion and motion away from the surface survive. Elastic tension can still lift the cloth after impact. A contact count is the number of free particles within 1e-10 m of the surface at the displayed frame.

## Measurements

Run **python scripts/check_contacts.py** in the project environment. The baseline uses 300 frames at 60 Hz, four substeps and twelve sweeps. Each sphere is centered at x=0, z=-0.25 m and y=floor + radius + 0.02 m. Changing radius also changes center height, keeping the bottom clearance constant.

| Radius (m) | First floor frame | First sphere frame | Peak floor count | Peak sphere count | Peak stretch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 24 | - | 43 | - | 2.894% |
| 0.22 | 23 | 15 | 19 | 12 | 6.095% |
| 0.30 | 24 | 8 | 4 | 24 | 5.511% |

Contact counts and strain use frame endpoints. Maximum penetration at substep endpoints was zero for floor alone and at most 1.12e-16 m across these sphere runs. Pins stayed fixed. With the 0.22 m sphere, 24 sweeps gave 3.953% peak stretch. Eight substeps and 12 sweeps gave 2.534%. The default sphere trial exceeds the 5% target. Reducing the distance travelled per prediction helped more in this experiment.

## Scope and learning implications

This is discrete vertex contact. Triangles can cut across a curved surface between valid vertices. A sufficiently fast particle can cross a small sphere between samples. There is no continuous collision detection, self-contact or friction. The viewer draws a wire sphere as a guide, with contact markers overlaid for visibility.

For a GNN, signed distance and normal can serve as local obstacle features. A learned SDF can be compared with these analytical references. Its gradient may have nonunit length, so validate both distance and normal quality before using it for projection.
