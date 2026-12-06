import numpy as np
import pytest
import torch
from opentwin.sensor_design import (greedy_d_optimal, identifiability, neural_sensitivities,
                                    numerical_sensitivities, uniform_indices, candidate_grid, fit_numerical)
from opentwin.physics import BOUNDS, observe


def test_design_is_unique_monotone_and_finds_independent_directions():
    rows = np.array([[1., 0.], [2., 0.], [0., 1.], [0., .5]])
    selected, history = greedy_d_optimal(rows, 2)
    assert len(np.unique(selected)) == 2
    assert np.linalg.matrix_rank(rows[selected]) == 2
    assert np.all(np.diff(history) >= 0)
    assert 1 in selected and 2 in selected


def test_identifiability_reports_rank_deficiency_without_fake_finite_precision():
    result = identifiability(np.array([[1., 2.], [2., 4.]]))
    assert result['rank'] == 1
    assert result['condition_number'] is None
    assert result['local_linear_error_correlation'] is None


def test_neural_sensitivities_use_physical_parameter_range_scaling():
    class Analytic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
        def forward(self, theta, points):
            return self.scale*(theta[:, :1]*points[:, 0][None]+theta[:, 1:2]*points[:, 1][None])
    coordinates = np.array([[.2, .3], [.8, 1.]])
    result = neural_sensitivities(Analytic(), [.1, 1.], [2., 0., 0.], coordinates)
    np.testing.assert_allclose(result, coordinates*(BOUNDS[:2, 1]-BOUNDS[:2, 0]))


def test_numerical_sensitivity_stability_and_noiseless_inverse():
    coords = candidate_grid()[[12, 28, 45, 58, 72, 85]]
    theta = np.array([.07, 1.8, 2.1, .15, -.12])
    a = numerical_sensitivities(theta[:2], theta[2:], coords, nx=65, relative_step=1e-3)
    b = numerical_sensitivities(theta[:2], theta[2:], coords, nx=65, relative_step=5e-4)
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=2e-3)
    measured = observe(theta, coords, nx=65)
    recovered, diagnostics = fit_numerical(coords, measured, theta[2:])
    np.testing.assert_allclose(recovered, theta[:2], rtol=2e-3, atol=1e-5)
    assert diagnostics['success']


def test_budget_and_candidate_contracts():
    points = candidate_grid()
    assert len(np.unique(uniform_indices(points, 8))) == 8
    with pytest.raises(ValueError):
        greedy_d_optimal(np.ones((3, 2)), 4)
    with pytest.raises(ValueError):
        greedy_d_optimal(np.ones((3, 2)), 2, sigma=0)
    with pytest.raises(ValueError):
        uniform_indices(points, 7)
