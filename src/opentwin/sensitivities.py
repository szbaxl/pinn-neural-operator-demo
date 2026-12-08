"""Tangent-linear PDE sensitivities with respect to normalized D and k."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import bmat, diags
from .physics import BOUNDS, source, drive


def _augmented_system(theta, nx):
    x = np.linspace(0, 1, nx)
    size = nx-2
    lap = diags([np.ones(size-1), -2*np.ones(size), np.ones(size-1)], [-1, 0, 1], format="csc")*(nx-1)**2
    d, k = theta[:2]
    width = BOUNDS[:2, 1]-BOUNDS[:2, 0]
    forcing = source(x[1:-1], theta[2:])

    def rhs(t, state):
        u, sd, sk = state.reshape(3, size)
        lap_u = lap@u
        coefficient = 3*k*u*u
        return np.concatenate([d*lap_u-k*u**3+forcing*drive(t),
                               d*(lap@sd)-coefficient*sd+width[0]*lap_u,
                               d*(lap@sk)-coefficient*sk-width[1]*u**3])

    def jac(t, state):
        u, sd, sk = state.reshape(3, size)
        linear = d*lap-diags(3*k*u*u, format="csc")
        lower_d = width[0]*lap-diags(6*k*u*sd, format="csc")
        lower_k = diags(-6*k*u*sk-3*width[1]*u*u, format="csc")
        return bmat([[linear, None, None], [lower_d, linear, None], [lower_k, None, linear]], format="csc")

    return x, rhs, jac


def observe_with_sensitivities(theta, coordinates, nx=65, rtol=1e-8, atol=1e-10):
    """Return values and du/dz, where theta[:2] = lower + interval_width * z."""
    theta, points = np.asarray(theta, float), np.asarray(coordinates, float)
    if theta.shape != (5,) or not np.isfinite(theta).all() or theta[0] <= 0 or theta[1] < 0:
        raise ValueError("Expected finite D>0, k>=0 and three source coefficients")
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or not np.isfinite(points).all() or np.any(points < 0) or np.any(points > 1):
        raise ValueError("Expected nonempty finite coordinates[points,2] in [0,1]^2")
    if nx < 5 or rtol <= 0 or atol <= 0:
        raise ValueError("Expected nx>=5 and positive integration tolerances")
    times = np.unique(np.r_[0., points[:, 1]])
    if len(times) == 1:
        return np.zeros(len(points)), np.zeros((len(points), 2)), {"augmented_solves": 0, "rhs_evaluations": 0, "jacobian_evaluations": 0}
    x, rhs, jac = _augmented_system(theta, nx)
    result = solve_ivp(rhs, (0., times[-1]), np.zeros(3*(nx-2)), method="BDF", jac=jac,
                       t_eval=times, rtol=rtol, atol=atol)
    if not result.success:
        raise RuntimeError(result.message)
    fields = np.zeros((len(times), nx, 3))
    fields[:, 1:-1, :] = result.y.T.reshape(len(times), 3, nx-2).transpose(0, 2, 1)
    sampled = RegularGridInterpolator((times, x), fields)(points[:, ::-1])
    return sampled[:, 0], sampled[:, 1:], {"augmented_solves": 1, "rhs_evaluations": result.nfev,
                                         "jacobian_evaluations": result.njev}
