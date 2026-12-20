# sgpe
Simulation of a Bose-Einstein condensate on the surface of a sphere with the dimensionless Gross-Pitaevskii equation
 
```math
i\,\partial_t \psi = \left[ -\tfrac{1}{2}\nabla^2 + g|\psi|^2 - i\omega\,\partial_\phi - \mu \right]\psi ,
```
 
where $\nabla^2$ is the angular Laplacian on the unit sphere and $\omega$ is a rotation about the $z$-axis.
Lengths are in units of the radius $R$, energies in $\hbar^2/(mR^2)$ and times in $mR^2/\hbar$.
 
- Real and imaginary time evolution (split-step, optional dissipation, adaptive filter against aliasing)
- Stationary states with the Newton-Kantorovich method (matrix-free Jacobian, LGMRES)
- Vortex dipole initial states, vortex core tracking
- Particle number, angular momentum, energies, plotting
 
Everything is done spectrally with spherical harmonics ([pyshtools](https://shtools.github.io/SHTOOLS/)) on an equiangular grid of $N \times 2N$ points ($N$ a power of 2).

