from dataclasses import replace
import json
import sys
import numpy as np
import pytest
import torch
from opentwin.models import pde_residual
from opentwin.sensor_inverse import (SensorInverse, make_sensor_batch, save_sensor_inverse,
                                     load_sensor_inverse, training_domain)
from opentwin.sensor_inverse_data import field_dataset, sample_batch


def observations():
    return make_sensor_batch([np.array([[.2, .3], [.5, .8], [.7, .6]]), np.array([[.4, .5]])],
                             [np.array([.1, .4, .3]), np.array([.2])], [2., .1, -.1], .02)


def test_permutation_and_ragged_padding_do_not_change_estimates():
    torch.manual_seed(7)
    model = SensorInverse().double()
    batch = observations().to(dtype=torch.float64)
    expected = model.parameters_from_observations(batch)
    order = torch.tensor([2, 0, 1])
    permuted = replace(batch, coordinates=batch.coordinates[:, order], measurements=batch.measurements[:, order], mask=batch.mask[:, order])
    torch.testing.assert_close(model.parameters_from_observations(permuted), expected, rtol=1e-12, atol=1e-12)
    # Padding may contain arbitrary data, including NaNs, without affecting gradients.
    padded = replace(batch, coordinates=torch.cat([batch.coordinates, torch.full((2, 5, 2), torch.nan)], 1),
                     measurements=torch.cat([batch.measurements, torch.full((2, 5), torch.nan)], 1),
                     mask=torch.cat([batch.mask, torch.zeros(2, 5, dtype=torch.bool)], 1))
    actual = model.parameters_from_observations(padded)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    actual.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.encoder_parameters())
    model.zero_grad(set_to_none=True)
    loss = model.observation_loss(padded)
    torch.testing.assert_close(loss, model.observation_loss(batch), rtol=1e-12, atol=1e-12)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    single = make_sensor_batch(batch.coordinates[1, :1].numpy(), batch.measurements[1, :1].numpy(), [2., .1, -.1], .02).to(dtype=torch.float64)
    torch.testing.assert_close(model.parameters_from_observations(single)[0], expected[1], rtol=1e-12, atol=1e-12)


def test_field_constraints_paired_queries_and_physics_gradient():
    torch.manual_seed(3)
    model, batch = SensorInverse().double(), observations().to(dtype=torch.float64)
    boundary = torch.tensor([[0., .7], [1., .2], [.4, 0.]], dtype=torch.float64)
    assert torch.count_nonzero(model(batch, boundary)) == 0
    points = torch.tensor([[.25, .45], [.65, .85]], dtype=torch.float64, requires_grad=True)
    value, theta = model.paired(batch, points)
    torch.testing.assert_close(value, model(batch, points).diagonal())
    residual = pde_residual(value, points, theta)
    residual.square().mean().backward()
    for weight in (model.point_encoder[0].weight, model.parameter_head[-1].weight, model.decoder.branch[0].weight):
        assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0
    assert ((theta[:, :2] > model.bounds[:2, 0]) & (theta[:, :2] < model.bounds[:2, 1])).all()


def test_empty_sets_invalid_coordinates_and_noise_are_rejected():
    with pytest.raises(ValueError):
        make_sensor_batch(np.empty((0, 2)), np.empty(0), [2., 0., 0.], .01)
    with pytest.raises(ValueError):
        make_sensor_batch(np.array([[1.1, .5]]), np.zeros(1), [2., 0., 0.], .01)
    with pytest.raises(ValueError):
        make_sensor_batch(np.array([[.1, .5]]), np.zeros(1), [2., 0., 0.], 0.)
    batch = observations()
    with pytest.raises(ValueError):
        SensorInverse().parameters_from_observations(replace(batch, mask=torch.zeros_like(batch.mask)))


def test_checkpoint_roundtrip_and_training_domain_flags(tmp_path):
    model, batch = SensorInverse(), observations()
    path = tmp_path/"set.pt"
    save_sensor_inverse(model, path, seed=12)
    loaded, checkpoint = load_sensor_inverse(path)
    torch.testing.assert_close(model.parameters_from_observations(batch), loaded.parameters_from_observations(batch), rtol=0, atol=0)
    flags = training_domain(batch, checkpoint)
    assert not flags["measurement_count"] and flags["source"] and flags["noise"] and flags["coordinates"]
    torch.save({"schema": "different"}, path)
    with pytest.raises(ValueError):
        load_sensor_inverse(path)


def test_cached_data_contract_and_noise_free_interpolation(tmp_path):
    path = tmp_path/"fields.npz"
    data, original = field_dataset(path, (2, 1, 1), seed=88)
    cached, reused = field_dataset(path, (2, 1, 1), seed=88)
    assert original["generated"] and not reused["generated"] and original["sha256"] == reused["sha256"]
    torch.testing.assert_close(data["train"]["fields"], cached["train"]["fields"], rtol=0, atol=0)
    with pytest.raises(ValueError):
        field_dataset(path, (3, 1, 1), seed=88)
    # A linear field is reproduced exactly by bilinear sampling at new coordinates.
    x, t = torch.meshgrid(torch.linspace(0, 1, 5), torch.linspace(0, 1, 7), indexing="xy")
    linear = {"theta": data["train"]["theta"], "fields": (2*x+3*t).expand(2, -1, -1)}
    batch = sample_batch(linear, torch.arange(2), torch.Generator().manual_seed(12), 4, 8, sigma=1e-10)
    torch.testing.assert_close(batch.measurements, 2*batch.coordinates[..., 0]+3*batch.coordinates[..., 1], rtol=1e-6, atol=1e-6)


def test_cli_accepts_noncanonical_layout_without_parameter_labels(tmp_path, monkeypatch):
    from opentwin.solve_inverse import main
    checkpoint, observations_file, output = [tmp_path/name for name in ("model.pt", "observations.npz", "estimate.npz")]
    save_sensor_inverse(SensorInverse(), checkpoint)
    coordinates = np.random.default_rng(4).uniform([.1, .1], [.9, 1.], (7, 2))
    np.savez_compressed(observations_file, coordinates=coordinates, measurements=np.zeros(7))
    monkeypatch.setattr(sys, "argv", ["solve_inverse", "--method", "set-operator", "--checkpoint", str(checkpoint),
                                      "--observations", str(observations_file), "--source", "2", "0.1", "-0.1", "--sigma", ".02", "--output", str(output)])
    main()
    with np.load(output, allow_pickle=False) as result:
        assert result["parameters"].shape == (2,) and result["field"].shape == (81, 129)
        assert result["predicted_measurements"].shape == (7,)
        assert not result["field"][0].any() and not result["field"][:, [0, -1]].any()
    report = json.loads(output.with_suffix(".json").read_text())
    assert report["measurement_count"] == 7 and report["within_declared_training_domain"]
