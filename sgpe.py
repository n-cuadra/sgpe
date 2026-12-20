"""
Numerical treatment of the dimensionless Gross-Pitaevskii equation (GPE) on the surface of a sphere.
 
All quantities are dimensionless:
    lengths in units of the sphere radius R, energies in units of hbar^2 / (m R^2),
    times in units of m R^2 / hbar.
 
The module is organised in four classes:
 
    SphericalGrid             grid, spherical harmonic transforms, multiplier arrays, spectral derivatives
    SphericalGPE              initial vortex dipole, conserved quantities, GPE functional, vortex tracking,
                              real / imaginary time stepping
    StationaryStateSolver     Newton(-Kantorovich) search for stationary solutions (fixed mu) of a SphericalGPE
    SpherePlotter             all plotting routines
"""
 
import numpy as np
import pyshtools as pysh
import cmocean
import matplotlib.pyplot as plt
from scipy.sparse.linalg import LinearOperator, lgmres
import scienceplots  # noqa: F401  (importing registers the 'science' matplotlib style)
 
 
###################################################################################################
# GRID
###################################################################################################
 
class SphericalGrid:
    """
    Equiangular (Driscoll-Healy, sampling = 2) grid on the unit sphere together with everything that
    only depends on the grid: spherical harmonic transforms, spectral derivatives and the
    multiplier arrays of the basic operators.
 
    Gridded data always has shape (N, 2N); axis 0 is the colatitude theta in [0, pi),
    axis 1 the azimuth phi in [0, 2 pi). Complex spherical harmonic coefficients have shape
    (2, lmax + 1, lmax + 1) with lmax = N/2 - 1. Index 0 along the first axis holds the
    coefficients with m >= 0, index 1 those with m < 0 (m -> -m).
 
    Parameters
    ----------
    N : int
        Number of grid points in theta direction (must be a power of 2). The phi direction has 2N points.
    """
 
    def __init__(self, N):
        if not (isinstance(N, (int, np.integer)) and N > 1 and N & (N - 1) == 0):
            raise ValueError(f'N must be a power of 2 (e.g. 64, 128, 256), got {N!r}.')
        self.N = N
        self.lmax = N // 2 - 1
        self.dangle = np.pi / N  # grid point separation
 
        self.theta = np.linspace(0, np.pi, N, endpoint=False)
        self.phi = np.linspace(0, 2 * np.pi, 2 * N, endpoint=False)
        self.THETA, self.PHI = np.meshgrid(self.theta, self.phi, indexing='ij')
 
        # Index arrays with the same shape as the coefficient array.
        # i = 0: m >= 0, i = 1: m < 0 (so the signed order is (-1)^i * m)
        i, l, m = np.indices((2, self.lmax + 1, self.lmax + 1))
        self.l_index = l
        self.m_signed = (1 - 2 * i) * m
 
        # Multiplier arrays: coefficient arrays multiplied with these give the respective operator.
        # All other operators follow from them: d/dphi = i * angmom_multiplier,
        # kinetic energy operator = -1/2 * laplacian_multiplier.
        self.laplacian_multiplier = -(l * (l + 1.)).astype(np.float64)        # angular laplacian: -l(l+1)
        self.angmom_multiplier = self.m_signed.astype(np.float64)             # L_z: m
 
    # ------------------------------------------------------------------ coordinate helpers
 
    @staticmethod
    def cot(x):
        """Cotangent."""
        return np.tan(np.pi / 2 - x)
 
    @staticmethod
    def sph2cart(theta, phi):
        """Spherical to cartesian coordinates on the unit sphere."""
        x = np.sin(theta) * np.cos(phi)
        y = np.sin(theta) * np.sin(phi)
        z = np.cos(theta)
        return x, y, z
 
    @staticmethod
    def cart2sph(x, y, z):
        """Cartesian to spherical coordinates."""
        r = np.sqrt(x**2 + y**2 + z**2)
        theta = np.arccos(z / r)
        phi = np.arctan2(y, x)
        return theta, phi
 
    # ------------------------------------------------------------------ transforms
 
    def to_coeffs(self, psi):
        """Complex grid (N, 2N) -> complex SH coefficients (orthonormal)."""
        return pysh.expand.SHExpandDHC(psi, norm=4, sampling=2)
 
    def to_grid(self, coeffs):
        """Complex SH coefficients (orthonormal) -> complex grid (N, 2N)."""
        return pysh.expand.MakeGridDHC(coeffs, norm=4, sampling=2, extend=False)
 
    def to_coeffs_real(self, f):
        """Real grid (N, 2N) -> real SH coefficients (orthonormal)."""
        return pysh.expand.SHExpandDH(f, norm=4, sampling=2)
 
    def to_grid_real(self, coeffs):
        """Real SH coefficients (orthonormal) -> real grid (N, 2N)."""
        return pysh.expand.MakeGridDH(coeffs, norm=4, sampling=2, extend=False)
 
    def spectrum(self, psi):
        """Power per spherical harmonic degree l of the gridded complex function psi."""
        return pysh.spectralanalysis.spectrum(self.to_coeffs(psi), normalization='ortho')
 
    # ------------------------------------------------------------------ derivatives
 
    def deriv_phi(self, psi):
        """
        Derivative of a complex function with respect to the azimuth phi.
        Spherical harmonics are eigenfunctions of d/dphi with eigenvalue i m.
        """
        return self.to_grid(1.0j * self.angmom_multiplier * self.to_coeffs(psi))
 
    def laplacian(self, psi):
        """
        Angular laplacian of a complex function.
        Spherical harmonics are eigenfunctions of it with eigenvalue -l(l+1).
        """
        return self.to_grid(self.to_coeffs(psi) * self.laplacian_multiplier)
 
    def laplacian_real(self, f):
        """Angular laplacian of a real function (expansion in real spherical harmonics)."""
        return self.to_grid_real(self.to_coeffs_real(f) * self.laplacian_multiplier)
 
 
###################################################################################################
# GROSS-PITAEVSKII EQUATION
###################################################################################################
 
class SphericalGPE:
    """
    Dimensionless GPE on the sphere,
 
        i dpsi/dt = [ -1/2 Lap + g |psi|^2 - i omega d/dphi - mu ] psi,
 
    with time evolution by split-stepping (real and imaginary time).
 
    Parameters
    ----------
    grid : SphericalGrid
    g : float
        Contact interaction strength (units of hbar^2/m).
    omega : float
        Frequency of external rotation (units of hbar/(m R^2)).
    mu : float
        Chemical potential (units of hbar^2/(m R^2)). Used in the GPE functional and in the real time
        step (if nonzero). The imaginary time step does not use it; it fixes the particle number instead.
    gamma : float
        Strength of dissipation in the real time evolution. Default: 0.
    filter_start : int, optional
        Initial SH degree above which the adaptive exponential filter of `step` acts.
        Default: max(lmax - 20, 10). It is adjusted dynamically if the spectrum grows at the edges.
    filter_alpha : float
        Strength of the adaptive exponential filter exp(-alpha (l - lstart)).
    """
 
    def __init__(self, grid, g, omega=0.0, mu=0.0, gamma=0.0, filter_start=None, filter_alpha=0.01):
        self.grid = grid
        self.g = g
        self.omega = omega
        self.mu = mu
        self.gamma = gamma
        
        if filter_start is None:
            self._filter_start_default = max(grid.lmax - 20, 10)
        else:
            self._filter_start_default = filter_start
        
        self.filter_start = self._filter_start_default  # lstart, changes dynamically during evolution
        self.filter_alpha = filter_alpha
 
        self._multiplier_cache = {}
 
    # ------------------------------------------------------------------ initial condition
 
    @staticmethod
    def vortex_dipole_phase(theta, phi, theta_plus, phi_plus, theta_minus, phi_minus):
        """
        Phase angle of a vortex at (theta_plus, phi_plus) and an antivortex at (theta_minus, phi_minus).
        It originates from the stereographic projection of the phase of a vortex-antivortex dipole
        in the flat 2D plane.
        """
        cot = SphericalGrid.cot
        denom1 = cot(theta / 2) * np.sin(phi) - cot(theta_plus / 2) * np.sin(phi_plus)
        num1 = cot(theta / 2) * np.cos(phi) - cot(theta_plus / 2) * np.cos(phi_plus)
        denom2 = cot(theta / 2) * np.sin(phi) - cot(theta_minus / 2) * np.sin(phi_minus)
        num2 = cot(theta / 2) * np.cos(phi) - cot(theta_minus / 2) * np.cos(phi_minus)
        return np.arctan2(num1, denom1) - np.arctan2(num2, denom2)
 
    def initial_vortex_dipole(self, theta_plus, phi_plus, theta_minus, phi_minus, bg_dens):
        """
        Gridded initial wave function sqrt(bg_dens) * exp(i * phase) of a vortex dipole: uniform density
        with imprinted phase. The vortex cores form in imaginary time evolution (step_imaginary with
        keep_phase=True).
 
        bg_dens: (uniform) density of the initial state
        """
        phaseangle = self.vortex_dipole_phase(self.grid.THETA, self.grid.PHI,
                                              theta_plus, phi_plus, theta_minus, phi_minus)
        return np.sqrt(bg_dens) * np.exp(1j * phaseangle)
 
    # ------------------------------------------------------------------ conserved quantities
 
    def particle_number(self, psi):
        """
        Particle number computed spectrally: sum of |coefficients|^2 (Parseval).
        If a spherical harmonic representation is not accurate enough, use particle_number_realspace.
        """
        return np.sum(np.abs(self.grid.to_coeffs(psi))**2)
 
    def particle_number_realspace(self, psi):
        """Particle number as a plain sum over the grid."""
        grid = self.grid
        return np.sum(grid.dangle**2 * np.sin(grid.THETA) * np.abs(psi)**2)
 
    def angular_momentum(self, psi):
        """z-component of the angular momentum of the wave function psi."""
        coeffs = self.grid.to_coeffs(psi)
        return np.sum(self.grid.angmom_multiplier * np.abs(coeffs)**2)
 
    # ------------------------------------------------------------------ functional and energy
 
    def functional(self, psi):
        """
        Stationary GPE functional F[psi] = -1/2 Lap psi + g |psi|^2 psi - i omega d_phi psi - mu psi.
        F = 0 for a stationary solution; it is the residual of the Newton(-Kantorovich) method.
        """
        grid = self.grid
        return (-0.5 * grid.laplacian(psi)
                + self.g * np.abs(psi)**2 * psi
                - 1.0j * self.omega * grid.deriv_phi(psi)
                - self.mu * psi)
 
    def energy(self, psi):
        """
        Energies of the wave function psi, computed spectrally.
 
        Returns (E_kin, E_int, E_rot).
        """
        grid = self.grid
        coeffs = grid.to_coeffs(psi)
        coeffs2 = grid.to_coeffs_real(np.abs(psi)**2)  # coefficients of |psi|^2 for the interaction energy
 
        ekin = -0.5 * np.sum(grid.laplacian_multiplier * np.abs(coeffs)**2)
        erot = self.omega * np.sum(grid.angmom_multiplier * np.abs(coeffs)**2)
        eint = np.sum(0.5 * self.g * coeffs2**2)
 
        return ekin, eint, erot
 
    # ------------------------------------------------------------------ vortex tracking
 
    def track_vortex(self, psi, theta_guess, phi_guess, max_iter=100, max_density_fraction=0.1,
              converged_density_fraction=1e-8, verbose=True):
        """
        Position (theta, phi) of the vortex of psi near the guess (theta_guess, phi_guess).
 
        max_iter:                  maximum number of Newton iterations
        max_density_fraction:      if the density at the current guess exceeds this fraction of the
                                   maximum density, convergence cannot be guaranteed and tracking is
                                   aborted (returns (0, 0))
        converged_density_fraction: below this fraction of the maximum density the guess counts as converged
 
        Returns (theta, phi).
        """
        lmax = self.grid.lmax
        grid = self.grid
 
        # SH coefficients of psi and of the gradients of its real and imaginary part (computed once)
        coeffs = grid.to_coeffs(psi)
        coeffs_real = pysh.expand.SHExpandDH(np.real(psi), norm=1, sampling=2)
        coeffs_imag = pysh.expand.SHExpandDH(np.imag(psi), norm=1, sampling=2)
 
        psi_theta_real, psi_phi_real = pysh.expand.MakeGradientDH(coeffs_real, sampling=2)
        psi_theta_imag, psi_phi_imag = pysh.expand.MakeGradientDH(coeffs_imag, sampling=2)
 
        coeffs_theta_real = grid.to_coeffs_real(psi_theta_real)
        coeffs_theta_imag = grid.to_coeffs_real(psi_theta_imag)
        coeffs_phi_real = grid.to_coeffs_real(psi_phi_real)
        coeffs_phi_imag = grid.to_coeffs_real(psi_phi_imag)
 
        max_dens = np.max(np.abs(psi)**2)
        theta, phi = theta_guess, phi_guess
 
        for counter in range(max_iter + 1):
            ylm_c = pysh.expand.spharm(lmax, theta, phi, normalization='ortho', kind='complex', degrees=False)
            ylm_r = pysh.expand.spharm(lmax, theta, phi, normalization='ortho', kind='real', degrees=False)
 
            psi_guess = np.sum(coeffs * ylm_c)
            dens = np.abs(psi_guess)**2
 
            if dens > max_density_fraction * max_dens:
                if verbose:
                    print('Guessed position too far away from vortex core. Try again!')
                    print('Density at guessed position: ' + str(dens))
                    print('It took ' + str(counter) + ' iterations to arrive here')
                return 0, 0
 
            if dens < converged_density_fraction * max_dens:
                if verbose:
                    print('Number of iterations to convergence: ' + str(counter))
                return theta, phi
 
            if counter == max_iter:
                break
 
            jacobian = np.array([[np.sum(coeffs_theta_real * ylm_r), np.sum(coeffs_phi_real * ylm_r)],
                                 [np.sum(coeffs_theta_imag * ylm_r), np.sum(coeffs_phi_imag * ylm_r)]])
            inv_jac = np.linalg.inv(jacobian)
 
            theta, phi = (theta - inv_jac[0, 0] * np.real(psi_guess) - inv_jac[0, 1] * np.imag(psi_guess),
                          phi - inv_jac[1, 0] * np.real(psi_guess) - inv_jac[1, 1] * np.imag(psi_guess))
 
        if verbose:
            print(f'Vortex tracking did not converge within {max_iter} iterations.')
        return theta, phi
 
    # ------------------------------------------------------------------ multipliers (cached)
 
    def _multiplier(self, dt, imaginary=False):
        """
        Array that is multiplied onto the SH coefficients to perform the kinetic and rotational part
        of one time step. Cached per (dt, omega, gamma), so changing these attributes is safe.
        """
        key = (imaginary, float(dt), float(self.omega), float(self.gamma))
        if key not in self._multiplier_cache:
            if len(self._multiplier_cache) > 8:
                self._multiplier_cache.clear()
            h = -0.5 * self.grid.laplacian_multiplier + self.omega * self.grid.angmom_multiplier
            if imaginary:
                self._multiplier_cache[key] = np.exp(-dt * h)
            else:
                self._multiplier_cache[key] = np.exp(dt * h / (1j - self.gamma))
        return self._multiplier_cache[key]
 
    # ------------------------------------------------------------------ time evolution
 
    def step(self, psi, dt, filtering=False):
        """
        One real time step (Strang splitting: half nonlinear - kinetic/rotation - half nonlinear),
        input and output are gridded wave functions.
 
        dt:        time step in units of m R^2 / hbar
        filtering: apply the adaptive exponential filter against aliasing (see `filter_start`)
        """
        denom = 1j - self.gamma
        psi = psi * np.exp(self.g * 0.5 * dt * np.abs(psi)**2 / denom)  # half step of nonlinear term
 
        coeffs = self.grid.to_coeffs(psi) * self._multiplier(dt)
 
        if filtering:
            self._adaptive_filter(coeffs)
 
        psi = self.grid.to_grid(coeffs)
 
        psi = psi * np.exp(-dt * self.mu / denom)
        
        psi = psi * np.exp(self.g * 0.5 * dt * np.abs(psi)**2 / denom)  # half step of nonlinear term
        return psi
 
    def step_coeffs(self, coeffs, dt):
        """
        One (first order) time step acting directly on SH coefficients: kinetic/rotation step followed
        by a full nonlinear step. Returns the coefficients after the step.
        """
        coeffs = coeffs * self._multiplier(dt)
        psi = self.grid.to_grid(coeffs)
        psi = psi * np.exp(self.g * dt * np.abs(psi)**2 / (1j - self.gamma))
        return self.grid.to_coeffs(psi)
 
    def step_imaginary(self, psi, dt, particle_number, keep_phase=True):
        """
        One imaginary time step. The chemical potential is not used; instead the particle number
        is kept fixed by renormalising after the step.
 
        particle_number: particle number the output is normalised to
        keep_phase:      if True, only the density is subjected to the imaginary time evolution and
                         the phase of psi stays unchanged
        """
        phase = np.angle(psi)
        psi = psi * np.exp(-self.g * dt * np.abs(psi)**2)  # nonlinear term
        coeffs = self.grid.to_coeffs(psi) * self._multiplier(dt, imaginary=True)
        psi = self.grid.to_grid(coeffs)
        current = self.particle_number(psi)
        if keep_phase:
            return np.sqrt(particle_number) * np.abs(psi) * np.exp(1.0j * phase) / np.sqrt(current)
        return np.sqrt(particle_number) * psi / np.sqrt(current)
 
    # ------------------------------------------------------------------ filtering
 
    def reset_filter(self):
        """Reset the adaptive filter start degree to its initial value."""
        self.filter_start = self._filter_start_default
 
    @staticmethod
    def _filter_in_place(coeffs, l_index, lstart, alpha, k=1):
        """Multiply all coefficients with l >= lstart by exp(-alpha (l - lstart)^k), in place."""
        coeffs[:, lstart:, :] *= np.exp(-alpha * (l_index[:, lstart:, :] - lstart)**k)
 
    def _adaptive_filter(self, coeffs):
        """Exponential filter whose start degree is lowered when the spectrum grows at the edge (in place)."""
        lmax = self.grid.lmax
        spectrum = pysh.spectralanalysis.spectrum(coeffs, normalization='ortho')
        lstart = self.filter_start
        if spectrum[lstart] > spectrum[lstart - 10]:
            lstart = max(lstart - 5, 2 * lmax // 3)
            self.filter_start = lstart
        self._filter_in_place(coeffs, self.grid.l_index, lstart, self.filter_alpha)
 
    def exponential_filter(self, psi, lstart, alpha, k=1):
        """
        Stand-alone exponential filter exp(-alpha (l - lstart)^k) for l >= lstart, to be used outside of
        time evolution. Returns the filtered gridded wave function.
        """
        coeffs = self.grid.to_coeffs(psi)
        self._filter_in_place(coeffs, self.grid.l_index, lstart, alpha, k)
        return self.grid.to_grid(coeffs)
 
 
###################################################################################################
# NEWTON(-Kantorovich): STATIONARY STATES
###################################################################################################
 
class StationaryStateSolver:
    """
    Newton(-Kantorovich) method for zeros of the GPE functional F[psi] (stationary states at fixed
    chemical potential mu, interaction g and rotation omega). The parameters are taken from the
    SphericalGPE the solver is created with, by reference: changing e.g. gpe.omega afterwards is
    picked up by the solver.
 
    Each Newton step solves J delta = F with the Jacobian J applied matrix-free through a
    scipy LinearOperator (unknowns: real and imaginary part of delta on the grid, 4 N^2 numbers)
    and the iterative solver lgmres. After `solve` the attributes `converged`, `n_iter` and
    `residual_history` hold information about the last run.
 
    Parameters
    ----------
    gpe : SphericalGPE
    """
 
    def __init__(self, gpe):
        self.gpe = gpe
        self.grid = gpe.grid
        self.converged = False
        self.n_iter = 0
        self.residual_history = []
 
    def residual(self, psi, F=None):
        """
        Residual norm sqrt(sum |F_lm|^2 / particle_number) of the functional of psi.
        F can be passed if it has already been computed.
        """
        if F is None:
            F = self.gpe.functional(psi)
        F_coeffs = self.grid.to_coeffs(F)
        return np.sqrt(np.sum(np.abs(F_coeffs)**2) / self.gpe.particle_number(psi))
 
    def jacobian_operator(self, psi):
        """
        LinearOperator of the Jacobian of F at the point psi. It acts on 1D arrays v of length 4N^2:
        the first 2N^2 entries are the real part of delta psi, the last 2N^2 the imaginary part
        (both flattened from the (N, 2N) grid, C order).
        """
        grid, g, omega, mu = self.grid, self.gpe.g, self.gpe.omega, self.gpe.mu
        N = grid.N
        n = 2 * N**2
        dphi_multiplier = 1.0j * grid.angmom_multiplier  # d/dphi acts as i m on the coefficients
 
        a, b = np.real(psi), np.imag(psi)
        d11 = g * (3 * a**2 + b**2) - mu  # position dependent prefactors, do not change during matvec
        d12 = 2 * g * a * b
        d22 = g * (3 * b**2 + a**2) - mu
 
        def matvec(v):
            v = np.asarray(v).reshape(-1)
            da = v[:n].reshape(N, 2 * N)
            db = v[n:].reshape(N, 2 * N)
 
            ca, cb = grid.to_coeffs(da), grid.to_coeffs(db)
            lap_a = np.real(grid.to_grid(ca * grid.laplacian_multiplier))
            lap_b = np.real(grid.to_grid(cb * grid.laplacian_multiplier))
            dphi_a = np.real(grid.to_grid(ca * dphi_multiplier))
            dphi_b = np.real(grid.to_grid(cb * dphi_multiplier))
 
            row1 = -0.5 * lap_a + d11 * da + d12 * db + omega * dphi_b
            row2 = d12 * da - omega * dphi_a - 0.5 * lap_b + d22 * db
            return np.concatenate((row1.ravel(), row2.ravel()))
 
        return LinearOperator(shape=(2 * n, 2 * n), matvec=matvec, dtype=np.float64)
 
    def solve(self, psi_guess, epsilon, maxiter=20, linear_rtol=0.09, linear_maxiter=10000,
              verbose=True, verbose_linear=True):
        """
        Run the Newton(-Kantorovich) iteration starting from psi_guess (shape (N, 2N)).
 
        epsilon:       tolerance, converged once the residual norm falls below it
        maxiter:       maximum number of Newton iterations
        linear_rtol:   relative tolerance of the inner linear solver (inexact Newton)
        verbose_linear: print the relative residual in every inner iteration (costs one extra
                       Jacobian application per inner iteration)
 
        Returns the final wave function. If the linear solver fails, an array of zeros is returned
        and `converged` is False. If maxiter is reached, the last iterate is returned and
        `converged` is False.
        """
        N = self.grid.N
        n = 2 * N**2
        psi = psi_guess
        self.converged = False
        self.residual_history = []
 
        for counter in range(maxiter + 1):
            F = self.gpe.functional(psi)
            res = self.residual(psi, F)
            self.residual_history.append(res)
            self.n_iter = counter
            if verbose:
                print(f'Newton iteration {counter}: residual {res:.3e}')
 
            if res < epsilon:
                self.converged = True
                if verbose:
                    print('Iterations to convergence:', counter)
                return psi
 
            if counter == maxiter:
                if verbose:
                    print('Maximum number of iterations reached without convergence.')
                return psi
 
            A = self.jacobian_operator(psi)
            b = np.concatenate((np.ravel(np.real(F)), np.ravel(np.imag(F))))
 
            callback = None
            if verbose_linear:
                b_norm = np.linalg.norm(b)
 
                def callback(xk):
                    print('   linear residual:', np.linalg.norm(b - A.matvec(xk)) / b_norm)
 
            result, info = lgmres(A, b, rtol=linear_rtol, callback=callback, maxiter=linear_maxiter)
 
            if info != 0:
                print(f'Linear solver did not converge. Info: {info}. Counter: {counter + 1}')
                return np.zeros(shape=(N, 2 * N), dtype=np.complex128)
 
            deltapsi = result[:n].reshape(N, 2 * N) + 1.0j * result[n:].reshape(N, 2 * N)
            psi = psi - deltapsi
 
 
###################################################################################################
# PLOTTING
###################################################################################################
 
class SpherePlotter:
    """
    Plotting routines for wave functions, spectra and the GPE functional. The plotter only knows the
    grid; the wave function to plot is passed to every plotting method.
 
    Parameters
    ----------
    grid : SphericalGrid
    style : str, sequence of str, or None
        matplotlib style(s) applied on construction. Default 'science' (needs LaTeX; use
        ('science', 'no-latex') if LaTeX is not installed). None leaves the rcParams untouched.
    font_size : int
        Base font size (tick labels are set to font_size - 1).
    """
 
    _LON_TICKS = ('0°', '90°', '180°', '270°', '360°')
 
    def __init__(self, grid, style='science', font_size=13):
        self.grid = grid
        if style is not None:
            plt.style.use(style)
            plt.rcParams.update({'font.size': font_size,
                                 'xtick.labelsize': font_size - 1,
                                 'ytick.labelsize': font_size - 1})
 
    # ------------------------------------------------------------------ small helpers
 
    def _lon_ticks(self, ax):
        N = self.grid.N
        ax.set_xticks(ticks=(0, N // 2, N, 3 * N / 2, 2 * N), labels=self._LON_TICKS)
 
    def _lat_ticks(self, ax):
        N = self.grid.N
        ax.set_yticks(ticks=(0, N // 4, N // 2, 3 * N // 4, N), labels=('90°', '45°', '0°', '-45°', '-90°'))
 
    def _colat_ticks(self, ax):
        N = self.grid.N
        ax.set_yticks(ticks=(0, N // 2, N), labels=('0°', '90°', '180°'))
 
    # ------------------------------------------------------------------ wave function
 
    def plot_wavefunction(self, psi, title='', subtitle='', path='', dpi=600, ftype='jpg'):
        """Density and phase of psi as maps over longitude and latitude. Returns the figure."""
        dens = np.abs(psi)**2
        phase_angle = np.angle(psi)
 
        fig, ax = plt.subplots(2, 1, figsize=(9, 8))
        plt.subplots_adjust(hspace=0.2)
 
        m1 = ax[0].pcolormesh(dens, cmap=cmocean.cm.thermal, vmin=0, vmax=np.max(dens))
        ax[0].invert_yaxis()
        ax[0].set_ylabel(r'Latitude', fontsize=16)
        self._lat_ticks(ax[0])
        self._lon_ticks(ax[0])
        ax[0].tick_params(axis='both', which='major', labelsize=14)
        cbar = fig.colorbar(m1, ax=ax[0], location='right')
        cbar.ax.set_ylabel(r'$|\psi|^2$ $\left[n_{\text{2D}}\right]$', fontsize=16)
        cbar.ax.tick_params(labelsize=14)
 
        m2 = ax[1].pcolormesh(phase_angle, cmap=cmocean.cm.balance, vmin=-np.pi, vmax=np.pi)
        ax[1].invert_yaxis()
        ax[1].set_xlabel(r'Longitude', fontsize=16)
        ax[1].set_ylabel(r'Latitude', fontsize=16)
        self._lat_ticks(ax[1])
        self._lon_ticks(ax[1])
        ax[1].tick_params(axis='both', which='major', labelsize=14)
        cbar = fig.colorbar(m2, ax=ax[1], location='right')
        cbar.ax.set_ylabel(r'Phase', fontsize=16)
        cbar.ax.set_yticks(ticks=[-np.pi, 0, np.pi], labels=[r'$-\pi$', '0', r'$+\pi$'])
        cbar.ax.tick_params(labelsize=14)
 
        if title:
            fig.suptitle(title, x=0.46, y=0.93, fontsize=20)
        if subtitle:
            fig.text(x=0.42, y=0, s=subtitle, fontsize=14, ha='left')
        if path:
            fig.savefig(path, dpi=dpi, bbox_inches='tight', format=ftype)
        return fig
 
    # ------------------------------------------------------------------ spectra
 
    def plot_spectrum(self, psi, title='', path='', dpi=600, ftype='jpg'):
        """Power per spherical harmonic degree l (log scale). Returns the figure."""
        spectrum = self.grid.spectrum(psi)
        fig, ax = plt.subplots(1, 1)
        ls = np.arange(0, self.grid.lmax + 1, 1)
        ax.plot(ls, spectrum, label='Power per degree')
        ax.grid()
        ax.legend(fontsize=10)
        ax.set_yscale('log')
        ax.set_xlim(0, self.grid.lmax)
        ax.set_xlabel(r'Spherical harmonic degree $l$')
        ax.set_ylabel('Power')
        if title:
            fig.suptitle(title, fontsize=12)
        if path:
            fig.savefig(path, dpi=dpi, bbox_inches='tight', format=ftype)
        return fig
 
    def plot_2d_spectrum(self, coeffs, title='', path=''):
        """
        Power of every single SH coefficient, with l on the vertical and m on the horizontal axis.
        coeffs: complex SH coefficient array of shape (2, lmax + 1, lmax + 1). Returns the figure.
        """
        # 2D array with l as first index and m from -lmax to lmax as second index
        grid2d = np.concatenate((np.flip(coeffs[1, :, 1:], axis=1), coeffs[0, :, :]), axis=1)
        spectrum = np.abs(grid2d)**2
        spectrum[spectrum == 0.0] = np.nan  # coefficients that do not exist are zero in the array
 
        lmax = coeffs.shape[1] - 1
        ls = np.arange(0, lmax + 1, 1)
        ms = np.arange(-lmax, lmax + 1, 1)
 
        fig, ax = plt.subplots(1, 1, figsize=(6, 4))
        if title:
            fig.suptitle(title, fontsize=12)
        logspec = np.log(spectrum)
        mappable = ax.pcolormesh(ms, ls, logspec, cmap=cmocean.cm.haline,
                                 vmin=np.nanmin(logspec), vmax=np.nanmax(logspec))
        ax.invert_yaxis()
        fig.colorbar(mappable, label='Power per coefficient', ax=ax)
        ax.tick_params(axis='both', which='major', labelsize=13)
        ax.set_xlabel(r'Spherical harmonic order $m$', fontsize=15)
        ax.set_ylabel(r'Spherical harmonic degree $l$', fontsize=15)
        if path:
            fig.savefig(path, dpi=300, bbox_inches='tight')
        return fig
 
    # ------------------------------------------------------------------ everything at once
 
    def plot_all(self, psi, wf_title='', spectrum_title='', spectrum2d_title='', wf_subtitle='',
                 wf_path='', spectrum_path='', spectrum2d_path='', dpi=600, ftype='jpg',
                 spectrum_2d=False, show=True):
        """Wave function plot and spectrum plot (optionally also the 2D spectrum), then plt.show()."""
        self.plot_wavefunction(psi, wf_title, wf_subtitle, wf_path, dpi, ftype)
        self.plot_spectrum(psi, spectrum_title, spectrum_path, dpi, ftype)
        if spectrum_2d:
            self.plot_2d_spectrum(self.grid.to_coeffs(psi), spectrum2d_title, spectrum2d_path)
        if show:
            plt.show()
 
    # ------------------------------------------------------------------ Newton(-Kantorovich) related
 
    def plot_functional(self, gpe, psi, path=''):
        """
        |F|^2 / particle_number, its logarithm and the phase of F, with F the GPE functional of psi.
 
        gpe: SphericalGPE (or subclass) whose parameters g, omega, mu define the functional
        """
        F = gpe.functional(psi)
        fig, ax = plt.subplot_mosaic([['A'], ['B'], ['C']], figsize=(7, 9))
        plt.subplots_adjust(wspace=0.2, hspace=0.3)
        func = np.abs(F)**2 / gpe.particle_number(psi)
        logfunc = np.log(func)
 
        m1 = ax['A'].pcolormesh(func, cmap=cmocean.cm.thermal, vmin=np.min(func), vmax=np.max(func))
        fig.colorbar(m1, label=r'$|F|^2 / N$', ax=ax['A'], location='right')
 
        m2 = ax['B'].pcolormesh(logfunc, cmap=cmocean.cm.thermal, vmin=np.min(logfunc), vmax=np.max(logfunc))
        fig.colorbar(m2, label=r'$\log \left ( |F|^2 / N \right ) $', ax=ax['B'], location='right')
 
        m3 = ax['C'].pcolormesh(np.angle(F), cmap=cmocean.cm.balance, vmin=-np.pi, vmax=np.pi)
        cb = fig.colorbar(m3, label=r'Phase of $F$', ax=ax['C'], location='right')
        cb.ax.set_yticks(ticks=[-np.pi, 0, np.pi], labels=[r'$-\pi$', '0', r'$+\pi$'])
 
        for key in 'ABC':
            ax[key].invert_yaxis()
            ax[key].set_xlabel(r'$\phi$')
            ax[key].set_ylabel(r'$\theta$')
            self._colat_ticks(ax[key])
            self._lon_ticks(ax[key])
 
        if path:
            fig.savefig(path, dpi=300, format='jpg', bbox_inches='tight')
        return fig
 
    def plot_residuals(self, residuals, path=''):
        """Newton(-Kantorovich) residual as a function of the iteration number (e.g. StationaryStateSolver.residual_history)."""
        fig, ax = plt.subplots(1, 1)
        ax.plot(np.arange(len(residuals)), residuals, linestyle='None', marker='.')
        ax.set_xlabel('Iterations')
        ax.set_ylabel('Residual')
        ax.set_yscale('log')
        if path:
            fig.savefig(path, dpi=300, bbox_inches='tight')
        return fig
 