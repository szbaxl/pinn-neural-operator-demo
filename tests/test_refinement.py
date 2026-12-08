import numpy as np
import pytest
import json
import sys
from pathlib import Path
from scipy.optimize import lsq_linear
from opentwin.physics import BOUNDS, observe, observation_layout
from opentwin.sensitivities import _augmented_system, observe_with_sensitivities
from opentwin.refinement import bounded_gauss_newton, refine_parameters, local_information, _bounded_linear_step


def test_augmented_ode_jacobian_matches_directional_difference():
    _, rhs, jac = _augmented_system(np.array([.08, 1.3, 2., .1, -.2]), 9)
    rng = np.random.default_rng(8)
    state, direction = rng.uniform(.01, .3, 21), rng.normal(size=21)
    epsilon = 1e-6
    finite = (rhs(.4, state+epsilon*direction)-rhs(.4, state-epsilon*direction))/(2*epsilon)
    np.testing.assert_allclose(jac(.4, state)@direction, finite, rtol=2e-8, atol=1e-8)


def test_tangent_derivatives_match_independent_parameter_differences():
    theta = np.array([.07, 1.8, 2.1, .15, -.12])
    points = np.vstack([observation_layout(), [[0., .3], [1., .9], [.4, 0.]]])
    predicted, derivative, work = observe_with_sensitivities(theta, points)
    np.testing.assert_allclose(predicted, observe(theta, points), atol=2e-7, rtol=2e-6)
    width = BOUNDS[:2, 1]-BOUNDS[:2, 0]
    finite = []
    for j in range(2):
        delta = np.zeros(5); delta[j] = width[j]*1e-4
        finite.append((observe(theta+delta, points)-observe(theta-delta, points))/(2e-4))
    np.testing.assert_allclose(derivative, np.column_stack(finite), atol=2e-6, rtol=3e-5)
    assert np.count_nonzero(derivative[-3:]) == 0 and work["augmented_solves"] == 1


def test_linear_diffusion_sensitivity_has_second_order_mesh_convergence():
    def analytic(d, points):
        a, w, t = d*np.pi**2, 2*np.pi, points[:, 1]
        response = (1-np.exp(-a*t))/a+.5*(a*np.sin(w*t)-w*np.cos(w*t)+w*np.exp(-a*t))/(a*a+w*w)
        return 2*response*np.sin(np.pi*points[:, 0])
    points = observation_layout()
    epsilon = 1e-5
    exact = (analytic(.1+epsilon, points)-analytic(.1-epsilon, points))/(2*epsilon)*.15
    errors = []
    for nx in (33, 65):
        _, derivative, _ = observe_with_sensitivities([.1, 0., 2., 0., 0.], points, nx=nx)
        errors.append(np.linalg.norm(derivative[:, 0]-exact))
    assert errors[0]/errors[1] > 3.5


def test_projected_gauss_newton_solves_an_active_bound_problem():
    matrix = np.array([[2., 0.], [0., 1.], [1., 1.]])
    target = matrix@np.array([1.4, .2])
    result = bounded_gauss_newton(lambda x: (matrix@x-target, matrix), [.2, .8])
    # Conditional minimization with x[0]=1 gives x[1]=0.4.
    np.testing.assert_allclose(result.unit_parameters, [1., .4], atol=2e-5)
    assert np.all(np.diff([row['cost'] for row in result.trace]) < 0)


def test_box_subproblem_matches_independent_linear_solver():
    rng = np.random.default_rng(51)
    for _ in range(8):
        jacobian, residual, unit = rng.normal(size=(6, 2)), rng.normal(size=6), rng.uniform(size=2)
        damping = .003
        step = _bounded_linear_step(jacobian, residual, unit, damping)
        matrix = np.vstack([jacobian, np.eye(2)*np.sqrt(damping)])
        target = np.r_[-residual, [0., 0.]]
        reference = lsq_linear(matrix, target, bounds=(-unit, 1-unit), tol=1e-12)
        np.testing.assert_allclose(step, reference.x, atol=1e-7, rtol=1e-6)


def test_coupled_boundary_regression_matches_trust_region_reference():
    case = json.loads((Path(__file__).parent/'fixtures/coupled_boundary_case.json').read_text())
    _, diagnostics = refine_parameters(case['coordinates'], case['measurements'], case['source'],
                                       case['initial_parameters'], case['sigma'])
    assert diagnostics['final_cost'] <= case['reference_cost']+1e-5*(1+case['reference_cost'])
    assert diagnostics['status'] not in ('evaluation_limit', 'iteration_limit', 'line_search_failure')


def test_noiseless_pde_parameters_recovered_and_objective_decreases():
    truth = [.07, 1.8]
    points, source = observation_layout(), [2.1, .15, -.12]
    measured = observe([*truth, *source], points)
    fitted, diagnostics = refine_parameters(points, measured, source, [.14, .6])
    np.testing.assert_allclose(fitted, truth, atol=2e-5)
    assert diagnostics['final_cost'] < diagnostics['initial_cost']*1e-8
    assert np.all(np.diff([row['cost'] for row in diagnostics['trace']]) < 0)


def test_uninformative_observations_report_rank_deficiency():
    points = np.array([[.2, 0.], [.7, 0.]])
    fitted, diagnostics = refine_parameters(points, [.01, -.01], [2., 0., 0.], [.1, 1.4])
    np.testing.assert_array_equal(fitted, [.1, 1.4])
    assert diagnostics['local_information']['numerical_rank'] == 0
    assert diagnostics['local_information']['condition_number'] is None
    assert diagnostics['augmented_solves'] == 0
    assert not local_information(np.array([[1., 1.]]), np.array([.5, .5]))['locally_full_rank']


def test_bad_derivatives_and_outside_initial_parameters_are_rejected():
    with pytest.raises(FloatingPointError):
        bounded_gauss_newton(lambda x: (np.array([np.nan]), np.ones((1, 2))), [.5, .5])
    with pytest.raises(ValueError):
        refine_parameters(observation_layout(), np.zeros(20), [2., 0., 0.], [.01, 1.4])


def test_refined_cli_exports_a_field_consistent_with_its_final_parameters(tmp_path, monkeypatch):
    from opentwin.physics import solve
    from opentwin.sensor_inverse import SensorInverse, save_sensor_inverse
    from opentwin.solve_inverse import main
    import torch
    torch.manual_seed(5)
    points = observation_layout()
    source, truth = [2.1, .15, -.12], [.07, 1.8]
    measurement_file, checkpoint, output = [tmp_path/name for name in ('observed.npz', 'model.pt', 'fit.npz')]
    np.savez_compressed(measurement_file, coordinates=points, measurements=observe([*truth, *source], points))
    save_sensor_inverse(SensorInverse(), checkpoint)
    monkeypatch.setattr(sys, 'argv', ['solve_inverse', '--method', 'set-operator', '--checkpoint', str(checkpoint),
                                    '--observations', str(measurement_file), '--source', '2.1', '.15', '-.12',
                                    '--refine', '--output', str(output)])
    main()
    with np.load(output, allow_pickle=False) as saved:
        np.testing.assert_allclose(saved['parameters'], truth, atol=3e-5)
        _, _, expected = solve(np.r_[saved['parameters'], source], nx=129, times=saved['t'])
        np.testing.assert_allclose(saved['field'], expected, atol=1e-9)
    report = json.loads(output.with_suffix('.json').read_text())
    assert report['field_backend'] == 'numerical_129_nodes' and report['pde_replay_performed']
