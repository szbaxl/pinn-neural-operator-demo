"""Conditional RealNVP for bounded physical parameters."""
import math
import numpy as np
import torch
from torch import nn
from .physics import BOUNDS, observation_layout


class AffineCoupling(nn.Module):
    def __init__(self, context_dim, width, flip):
        super().__init__()
        self.flip = flip
        self.net = nn.Sequential(nn.Linear(context_dim+1, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, values, context, inverse=False):
        a, b = (values[:, 1:2], values[:, 0:1]) if self.flip else (values[:, 0:1], values[:, 1:2])
        shift, raw_scale = self.net(torch.cat([a, context], -1)).chunk(2, -1)
        log_scale = 2*torch.tanh(raw_scale/2)
        if inverse:
            b, logdet = (b-shift)*torch.exp(-log_scale), -log_scale[:, 0]
        else:
            b, logdet = b*torch.exp(log_scale)+shift, log_scale[:, 0]
        result = torch.cat([b, a], -1) if self.flip else torch.cat([a, b], -1)
        return result, logdet


class ConditionalPosterior(nn.Module):
    """q(D,k | 20 fixed-location observations, known source, known noise).

    The checkpoint fixes the observation layout. A logit transform keeps
    parameter samples within the physical bounds.
    """
    def __init__(self, width=96, layers=6):
        super().__init__()
        self.width, self.layer_count = width, layers
        self.context = nn.Sequential(nn.Linear(24, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.couplings = nn.ModuleList([AffineCoupling(width, width, bool(i % 2)) for i in range(layers)])
        self.register_buffer("condition_mean", torch.zeros(24))
        self.register_buffer("condition_std", torch.ones(24))
        self.register_buffer("bounds", torch.tensor(BOUNDS[:2], dtype=torch.float32))

    def encode_context(self, condition):
        return self.context((condition-self.condition_mean)/self.condition_std)

    def transform(self, values, context, inverse=False):
        logdet = values.new_zeros(len(values))
        layers = reversed(self.couplings) if inverse else self.couplings
        for layer in layers:
            values, delta = layer(values, context, inverse=inverse)
            logdet = logdet+delta
        return values, logdet

    def log_prob(self, parameters, condition):
        low, width = self.bounds[:, 0], self.bounds[:, 1]-self.bounds[:, 0]
        unit = (parameters-low)/width
        valid = ((unit > 0) & (unit < 1)).all(-1)
        unit = unit.clamp(1e-7, 1-1e-7)
        unbounded = torch.log(unit)-torch.log1p(-unit)
        log_jacobian = (-torch.log(width)-torch.log(unit)-torch.log1p(-unit)).sum(-1)
        latent, logdet = self.transform(unbounded, self.encode_context(condition))
        log_base = -.5*(latent.square()+math.log(2*math.pi)).sum(-1)
        return (log_base+logdet+log_jacobian).masked_fill(~valid, -torch.inf)

    @torch.no_grad()
    def sample(self, condition, count, generator=None):
        if count < 1:
            raise ValueError("Sample count must be positive")
        context = self.encode_context(condition).repeat_interleave(count, dim=0)
        latent = torch.randn((len(context), 2), dtype=condition.dtype, device=condition.device, generator=generator)
        unbounded, _ = self.transform(latent, context, inverse=True)
        unit = torch.sigmoid(unbounded).clamp(1e-7, 1-1e-7)
        parameters = self.bounds[:, 0]+unit*(self.bounds[:, 1]-self.bounds[:, 0])
        return parameters.reshape(len(condition), count, 2)


def conditions(observations, coefficients, sigma):
    y = np.asarray(observations)
    if y.ndim != 2 or y.shape[1] != 20 or not np.isfinite(y).all():
        raise ValueError("Expected finite [cases,20] observations in fixed layout order")
    coefficients = np.asarray(coefficients)
    if coefficients.shape == (3,):
        coefficients = np.tile(coefficients, (len(y), 1))
    noise = np.broadcast_to(np.asarray(sigma), (len(y),))
    if coefficients.shape != (len(y), 3) or not np.isfinite(coefficients).all() or np.any(noise <= 0) or not np.isfinite(noise).all():
        raise ValueError("Expected finite known source coefficients and positive known noise")
    return np.c_[y, coefficients, np.log(noise)].astype(np.float32)


def load_posterior(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["schema"] != "20 observations, a0,a1,a2, log(sigma) -> D,k":
        raise ValueError("Unsupported conditional posterior schema")
    model = ConditionalPosterior(checkpoint["width"], checkpoint["layers"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
