"""Dimensionless nonlinear diffusion-reaction reference model."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags
from scipy.interpolate import RegularGridInterpolator

BOUNDS = np.array([[.03, .18], [.3, 2.5], [1., 3.], [-.35, .35], [-.35, .35]])
PARAMETERS = ("diffusivity", "reaction", "source_a0", "source_a1", "source_a2")
SENSORS = np.linspace(0, 1, 17)


def observation_layout():
    """Twenty observation coordinates in time-major order."""
    x, t = np.meshgrid([.2, .4, .6, .8], [.15, .3, .5, .75, 1.])
    return np.c_[x.ravel(), t.ravel()]


def source(x, coefficients):
    a0, a1, a2 = coefficients
    return np.sin(np.pi*x)*(a0+a1*np.cos(np.pi*x)+a2*np.cos(2*np.pi*x))


def drive(t):
    return 1 + .5*np.sin(2*np.pi*t)


def solve(theta, nx=65, times=None, rtol=1e-7, atol=1e-9):
    """Second-order central differences, implicit BDF, analytic sparse Jacobian.

    Returns u[time,space]; exact zero initial and endpoint values.
    """
    theta = np.asarray(theta, dtype=float)
    times = np.linspace(0, 1, 41) if times is None else np.asarray(times, dtype=float)
    if theta.shape != (5,) or not np.isfinite(theta).all() or theta[0] <= 0 or theta[1] < 0:
        raise ValueError("Expected five finite parameters, D > 0 and k >= 0")
    if nx < 5 or times.ndim != 1 or len(times) < 2 or times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Use nx >= 5 and strictly increasing times starting at zero")
    x = np.linspace(0, 1, nx)
    d, k = theta[:2]
    lap = diags([np.ones(nx-3), -2*np.ones(nx-2), np.ones(nx-3)], [-1, 0, 1], format="csc")*(nx-1)**2
    forcing = source(x[1:-1], theta[2:])
    def rhs(t, u):
        return d*(lap@u)-k*u**3+forcing*drive(t)
    def jac(t, u):
        return d*lap-diags(3*k*u*u, format="csc")
    solution = solve_ivp(rhs, (0, times[-1]), np.zeros(nx-2), t_eval=times,
                         method="BDF", jac=jac, rtol=rtol, atol=atol)
    if not solution.success:
        raise RuntimeError(solution.message)
    u = np.zeros((len(times), nx))
    u[:, 1:-1] = solution.y.T
    return x, times, u


def observe(theta, coordinates, nx=65):
    """Interpolate in space at (x,t) coordinates; solve at the requested times."""
    coordinates = np.asarray(coordinates)
    times = np.unique(np.r_[0., coordinates[:, 1]])
    if len(times) < 2:
        return np.zeros(len(coordinates))
    x, t, u = solve(theta, nx=nx, times=times)
    return RegularGridInterpolator((t, x), u)(coordinates[:, ::-1])


def sample_parameters(n, seed=42, stress=False):
    if n < 1:
        raise ValueError("Sample count must be positive")
    rng = np.random.default_rng(seed)
    # Stratify each parameter using a Latin-hypercube design.
    unit = np.column_stack([(rng.permutation(n)+rng.random(n))/n for _ in range(5)])
    theta = BOUNDS[:, 0]+unit*(BOUNDS[:, 1]-BOUNDS[:, 0])
    if stress:
        theta[:, 0] = rng.uniform(.012, .027, n)  # Lower-diffusivity test range.
    return theta
