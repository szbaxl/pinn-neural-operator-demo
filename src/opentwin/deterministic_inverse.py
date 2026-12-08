"""Observation encoder and field decoder for parameter estimation."""
import numpy as np
import torch
from torch import nn
from .physics import BOUNDS, observation_layout
from .models import DeepONet


def make_inputs(measurements, source, sigma):
    values = np.asarray(measurements)
    if values.ndim == 1:
        values = values[None]
    if values.ndim != 2 or values.shape[1] != 20 or not np.isfinite(values).all():
        raise ValueError("Expected finite [cases,20] time-major observations")
    source = np.asarray(source)
    if source.shape == (3,):
        source = np.tile(source, (len(values), 1))
    noise = np.broadcast_to(np.asarray(sigma), (len(values),))
    if source.shape != (len(values), 3) or not np.isfinite(source).all() or not np.isfinite(noise).all() or np.any(noise <= 0):
        raise ValueError("Source must be finite and known noise scale positive")
    return np.c_[values, source, np.log(noise)].astype(np.float32)


class InverseOperator(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.width = width
        self.encoder = nn.Sequential(nn.Linear(24, width), nn.SiLU(), nn.Linear(width, width),
                                     nn.SiLU(), nn.Linear(width, 2))
        self.decoder = DeepONet()
        self.register_buffer("input_mean", torch.zeros(24))
        self.register_buffer("input_std", torch.ones(24))
        self.register_buffer("bounds", torch.tensor(BOUNDS[:2], dtype=torch.float32))

    def parameters_from_observations(self, inputs):
        unit = torch.sigmoid(self.encoder((inputs-self.input_mean)/self.input_std))
        return self.bounds[:, 0]+unit*(self.bounds[:, 1]-self.bounds[:, 0])

    def theta(self, inputs):
        return torch.cat([self.parameters_from_observations(inputs), inputs[:, 20:23]], -1)

    def forward(self, inputs, coordinates):
        return self.decoder(self.theta(inputs), coordinates)

    def paired(self, inputs, coordinates):
        theta = self.theta(inputs)
        return self.decoder.paired(theta, coordinates), theta


def load_inverse_operator(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint["schema"] != "deterministic: 20 observations,a0,a1,a2,log(sigma) -> D,k,u(x,t)":
        raise ValueError("Unsupported deterministic inverse checkpoint")
    if not np.allclose(checkpoint["coordinates"].numpy(), observation_layout()):
        raise ValueError("Checkpoint observation geometry differs from this implementation")
    model = InverseOperator(checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
