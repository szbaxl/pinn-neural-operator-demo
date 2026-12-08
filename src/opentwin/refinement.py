"""Box-constrained damped Gauss-Newton refinement with tangent PDE derivatives."""
from dataclasses import dataclass
from itertools import product
import time
import numpy as np
from .physics import BOUNDS
from .sensitivities import observe_with_sensitivities


@dataclass
class GaussNewtonResult:
    unit_parameters: np.ndarray
    residual: np.ndarray
    jacobian: np.ndarray
    status: str
    evaluations: int
    trace: list


def _bounded_linear_step(jacobian, residual, unit, damping):
    """Solve the damped linearized box problem by enumerating its active faces."""
    size = len(unit)
    matrix = np.vstack([jacobian, np.eye(size)*np.sqrt(damping)])
    target = np.r_[-residual, np.zeros(size)]
    lower, upper = -unit, 1-unit
    best, best_cost = np.zeros(size), float(target@target)
    for face in product((-1, 0, 1), repeat=size):
        face = np.asarray(face)
        fixed, free = face != 0, face == 0
        step = np.where(face == -1, lower, np.where(face == 1, upper, 0.))
        if free.any():
            rhs = target-matrix[:, fixed]@step[fixed]
            step[free] = np.linalg.lstsq(matrix[:, free], rhs, rcond=None)[0]
        if np.any(step < lower-1e-12) or np.any(step > upper+1e-12):
            continue
        step = np.clip(step, lower, upper)
        cost = float(np.sum((matrix@step-target)**2))
        if cost < best_cost:
            best, best_cost = step, cost
    return best


def bounded_gauss_newton(evaluate, initial, max_iterations=20, max_evaluations=50,
                         gradient_tolerance=1e-6, step_tolerance=1e-8, cost_tolerance=1e-10):
    """Minimize half squared residual norm on a unit box with 1–4 parameters."""
    unit = np.asarray(initial, float).copy()
    if unit.ndim != 1 or not 1 <= len(unit) <= 4 or not np.isfinite(unit).all() or np.any(unit < 0) or np.any(unit > 1):
        raise ValueError("Expected 1–4 initial parameters in the unit box")
    if min(max_iterations, max_evaluations) < 1 or min(gradient_tolerance, step_tolerance, cost_tolerance) <= 0:
        raise ValueError("Iteration budgets and tolerances must be positive")
    evaluations = 0

    def checked(point):
        nonlocal evaluations
        residual, jacobian = (np.asarray(value, float) for value in evaluate(point))
        evaluations += 1
        if residual.ndim != 1 or not len(residual) or jacobian.shape != (len(residual), len(unit)):
            raise ValueError("Expected residual[observations] and Jacobian[observations,parameters]")
        if not np.isfinite(residual).all() or not np.isfinite(jacobian).all():
            raise FloatingPointError("Non-finite residual or Jacobian")
        return residual, jacobian

    residual, jacobian = checked(unit)
    cost = .5*float(residual@residual)
    trace = [{"iteration": 0, "cost": cost, "unit_parameters": unit.tolist(), "evaluations": evaluations}]
    scale = max(float(np.linalg.norm(jacobian, 2)**2), 1.)
    damping = 1e-4*scale
    status = "iteration_limit"
    for iteration in range(1, max_iterations+1):
        gradient = jacobian.T@residual
        projected_gradient = unit-np.clip(unit-gradient, 0., 1.)
        if np.linalg.norm(projected_gradient, np.inf) <= gradient_tolerance:
            status = "projected_gradient_tolerance"
            break
        # Clipping an unconstrained step is inaccurate when box constraints couple columns.
        direction = _bounded_linear_step(jacobian, residual, unit, damping)
        if gradient@direction >= 0:
            direction = np.clip(unit-gradient/(scale+damping), 0., 1.)-unit
        if np.linalg.norm(direction, np.inf) <= step_tolerance:
            status = "step_tolerance"
            break
        accepted = False
        for backtrack in range(9):
            if evaluations >= max_evaluations:
                status = "evaluation_limit"
                break
            alpha = .5**backtrack
            candidate = np.clip(unit+alpha*direction, 0., 1.)
            new_residual, new_jacobian = checked(candidate)
            new_cost = .5*float(new_residual@new_residual)
            if new_cost <= cost+1e-4*alpha*float(gradient@direction):
                previous_cost = cost
                unit, residual, jacobian, cost = candidate, new_residual, new_jacobian, new_cost
                trace.append({"iteration": iteration, "cost": cost, "unit_parameters": unit.tolist(),
                              "evaluations": evaluations, "step_scale": alpha, "damping": damping})
                damping = max(damping/3, 1e-12*scale)
                accepted = True
                if previous_cost-cost <= cost_tolerance*max(1., previous_cost):
                    status = "cost_tolerance"
                break
        if status in ("evaluation_limit", "cost_tolerance"):
            break
        if not accepted:
            damping *= 10
            if damping > 1e12*scale:
                status = "line_search_failure"
                break
    return GaussNewtonResult(unit, residual, jacobian, status, evaluations, trace)


def local_information(jacobian, unit):
    singular = np.linalg.svd(jacobian, compute_uv=False)
    tolerance = np.finfo(float).eps*max(jacobian.shape)*(singular[0] if len(singular) else 0.)
    rank = int(np.count_nonzero(singular > tolerance))
    full_rank = rank == jacobian.shape[1]
    return {"singular_values": singular.tolist(), "numerical_rank": rank,
            "condition_number": float(singular[0]/singular[-1]) if full_rank else None,
            "active_bounds": ((unit <= 1e-5) | (unit >= 1-1e-5)).tolist(),
            "locally_full_rank": full_rank}


def refine_parameters(coordinates, measurements, source, initial, sigma=.01, nx=65, max_iterations=20):
    points, measured = np.asarray(coordinates, float), np.asarray(measurements, float)
    coefficients, initial = np.asarray(source, float), np.asarray(initial, float)
    if points.ndim != 2 or points.shape[1] != 2 or measured.shape != (len(points),) or not np.isfinite(measured).all():
        raise ValueError("Expected coordinates[points,2] and finite measurements[points]")
    if coefficients.shape != (3,) or not np.isfinite(coefficients).all() or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected three finite source coefficients and positive noise sigma")
    if initial.shape != (2,) or not np.isfinite(initial).all():
        raise ValueError("Expected two finite initial physical parameters")
    lower, width = BOUNDS[:2, 0], BOUNDS[:2, 1]-BOUNDS[:2, 0]
    counts = {"augmented_solves": 0, "rhs_evaluations": 0, "jacobian_evaluations": 0}

    def evaluate(unit):
        predicted, jacobian, work = observe_with_sensitivities(np.r_[lower+unit*width, coefficients], points, nx=nx)
        for name in counts:
            counts[name] += work[name]
        return (predicted-measured)/sigma, jacobian/sigma

    start = time.perf_counter()
    result = bounded_gauss_newton(evaluate, (initial-lower)/width, max_iterations=max_iterations)
    elapsed = time.perf_counter()-start
    parameters = lower+result.unit_parameters*width
    diagnostics = {"status": result.status, "evaluations": result.evaluations, **counts,
                   "initial_parameters": initial.tolist(), "final_parameters": parameters.tolist(),
                   "initial_cost": result.trace[0]["cost"], "final_cost": result.trace[-1]["cost"],
                   "fit_seconds": elapsed, "fit_grid_nodes": nx, "noise_sigma": sigma,
                   "local_information": local_information(result.jacobian, result.unit_parameters), "trace": result.trace}
    return parameters, diagnostics
