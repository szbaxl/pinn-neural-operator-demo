"""Deterministic local sensor design and sensitivity/identifiability diagnostics."""
import numpy as np
import torch
from scipy.optimize import least_squares
from .physics import BOUNDS, observe


def candidate_grid():
    x, t = np.meshgrid(np.linspace(.1, .9, 9), np.linspace(.1, 1., 10))
    return np.c_[x.ravel(), t.ravel()]


def neural_sensitivities(model, nominal, source, coordinates):
    """du/dz where z parameterizes the two declared physical intervals."""
    dtype = next(model.parameters()).dtype
    parameters = torch.tensor(nominal, dtype=dtype, requires_grad=True)
    coefficients = torch.tensor(source, dtype=dtype)
    points = torch.tensor(coordinates, dtype=dtype)
    def forward(dk):
        return model(torch.cat([dk, coefficients])[None], points)[0]
    jacobian = torch.autograd.functional.jacobian(forward, parameters)
    return jacobian.detach().numpy()*(BOUNDS[:2, 1]-BOUNDS[:2, 0])


def numerical_sensitivities(nominal, source, coordinates, nx=129, relative_step=1e-3):
    """Independent central differences in normalized-parameter coordinates."""
    nominal = np.asarray(nominal, dtype=float)
    if nominal.shape != (2,) or not np.isfinite(nominal).all() or relative_step <= 0:
        raise ValueError('Expected two finite nominal parameters and a positive step')
    width = BOUNDS[:2, 1]-BOUNDS[:2, 0]
    result = []
    for j in range(2):
        delta = np.zeros(2)
        delta[j] = width[j]*relative_step
        if (nominal-delta)[0] <= 0 or (nominal-delta)[1] < 0:
            raise ValueError('Central difference leaves the physical domain')
        plus = observe(np.r_[nominal+delta, source], coordinates, nx=nx)
        minus = observe(np.r_[nominal-delta, source], coordinates, nx=nx)
        result.append((plus-minus)/(2*relative_step))
    return np.column_stack(result)


def greedy_d_optimal(jacobian, budget, sigma=.01, ridge=1e-6):
    """Select distinct rows by local regularized logdet gain, without a prior."""
    jacobian = np.asarray(jacobian, dtype=float)
    if (jacobian.ndim != 2 or jacobian.shape[1] != 2 or not np.isfinite(jacobian).all()
        or not isinstance(budget, (int, np.integer)) or not 1 <= budget <= len(jacobian)
        or not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError('Use a finite [candidates,2] Jacobian, valid budget, positive sigma/ridge')
    rows = jacobian/sigma
    information = np.eye(2)*ridge
    selected, history = [], []
    for _ in range(budget):
        trial = information[None]+np.einsum('ni,nj->nij', rows, rows)
        signs, scores = np.linalg.slogdet(trial)
        scores[signs <= 0] = -np.inf
        scores[selected] = -np.inf
        chosen = int(np.argmax(scores))
        if not np.isfinite(scores[chosen]):
            raise RuntimeError('No numerically valid sensor candidate remains')
        selected.append(chosen)
        information = trial[chosen]
        history.append(float(scores[chosen]))
    return np.array(selected, dtype=int), np.array(history)


def identifiability(jacobian, sigma=.01):
    jacobian = np.asarray(jacobian, dtype=float)/sigma
    if jacobian.ndim != 2 or jacobian.shape[1] != 2 or len(jacobian) < 2 or not np.isfinite(jacobian).all():
        raise ValueError('At least two finite sensitivity rows are required')
    values = np.linalg.svd(jacobian, compute_uv=False)
    rank = int(np.linalg.matrix_rank(jacobian))
    info = jacobian.T@jacobian
    determinant = float(np.linalg.det(info))
    correlation = None
    if rank == 2:
        covariance_shape = np.linalg.inv(info)
        correlation = float(covariance_shape[0, 1]/np.sqrt(covariance_shape[0, 0]*covariance_shape[1, 1]))
    return {'singular_values': values.tolist(), 'rank': rank,
            'condition_number': float(values[0]/values[-1]) if rank == 2 else None,
            'unregularized_logdet': float(np.log(determinant)) if rank == 2 and determinant > 0 else None,
            'local_linear_error_correlation': correlation}


def uniform_indices(points, budget):
    if budget < 2 or budget > 20 or budget % 2:
        raise ValueError('Uniform comparison uses an even budget from 2 to 20')
    times = np.array([1.]) if budget == 2 else np.linspace(.1, 1., budget//2)
    desired = np.array([[x, t] for t in times for x in (.3, .7)])
    selected = np.argmin(((desired[:, None]-points[None])**2).sum(-1), axis=1)
    if len(np.unique(selected)) != budget:
        raise ValueError('Candidate grid cannot represent a unique uniform comparison')
    return selected


def fit_numerical(coordinates, measured, source, sigma=.01, initial=(.105, 1.4), nx=65):
    """Bounded deterministic least squares; no parameter labels or posterior."""
    width, low = BOUNDS[:2, 1]-BOUNDS[:2, 0], BOUNDS[:2, 0]
    start = (np.asarray(initial)-low)/width
    if np.any(start <= 0) or np.any(start >= 1):
        raise ValueError('Initial parameters must be inside the inversion bounds')
    calls = 0
    def residual(unit):
        nonlocal calls
        calls += 1
        return (observe(np.r_[low+unit*width, source], coordinates, nx=nx)-measured)/sigma
    result = least_squares(residual, start, jac='3-point', diff_step=1e-3, bounds=(0., 1.),
                           max_nfev=60, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    return low+result.x*width, {'success': bool(result.success), 'status': int(result.status),
                              'solver_calls': calls, 'scaled_residual_norm': float(np.linalg.norm(result.fun))}
