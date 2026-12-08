"""DeepONet and inverse PINN models."""
import math
import numpy as np
import torch
from torch import nn
from .physics import SENSORS, BOUNDS


def mlp(inputs, outputs, width=64):
    return nn.Sequential(nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, width),
                         nn.Tanh(), nn.Linear(width, outputs))


def torch_source(x, coefficients):
    return torch.sin(torch.pi*x)*(coefficients[..., 0]+coefficients[..., 1]*torch.cos(torch.pi*x)
                                  +coefficients[..., 2]*torch.cos(2*torch.pi*x))


def encode(theta):
    sensors = torch.as_tensor(SENSORS, dtype=theta.dtype, device=theta.device)
    sampled = torch_source(sensors[None, :], theta[:, 2:, None].transpose(1, 2))
    # Scale parameters using the fixed physical intervals.
    limits = torch.as_tensor(BOUNDS[:2], dtype=theta.dtype, device=theta.device)
    scaled = 2*(theta[:, :2]-limits[:, 0])/(limits[:, 1]-limits[:, 0])-1
    return torch.cat([sampled/2., scaled], dim=-1)


def features(xt):
    x, t = xt[..., 0:1], xt[..., 1:2]
    return torch.cat([2*x-1, 2*t-1, torch.sin(torch.pi*x), torch.cos(torch.pi*x),
                      torch.sin(2*torch.pi*t), torch.cos(2*torch.pi*t)], dim=-1)


def envelope(xt):
    # The envelope vanishes at both boundaries and at t=0.
    return 4*xt[..., 0]*(1-xt[..., 0])*xt[..., 1]


class DeepONet(nn.Module):
    def __init__(self, width=64, rank=32):
        super().__init__()
        self.width, self.rank = width, rank
        self.branch = mlp(len(SENSORS)+2, rank, width)
        self.trunk = mlp(6, rank, width)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, theta, xt):
        """Evaluate a parameter batch at shared coordinates of shape [points,2]."""
        b, z = self.branch(encode(theta)), self.trunk(features(xt))
        return (b@z.T/math.sqrt(self.rank)+self.bias)*envelope(xt)[None, :]

    def paired(self, theta, xt):
        """Evaluate one coordinate per parameter row for PDE autodiff."""
        return ((self.branch(encode(theta))*self.trunk(features(xt))).sum(-1)/math.sqrt(self.rank)
                +self.bias)*envelope(xt)


def pde_residual(prediction, xt, theta):
    gradient = torch.autograd.grad(prediction.sum(), xt, create_graph=True)[0]
    second_x = torch.autograd.grad(gradient[:, 0].sum(), xt, create_graph=True)[0][:, 0]
    forcing = torch_source(xt[:, 0], theta[:, 2:])*(1+.5*torch.sin(2*torch.pi*xt[:, 1]))
    return gradient[:, 1]-theta[:, 0]*second_x+theta[:, 1]*prediction**3-forcing


class InversePINN(nn.Module):
    def __init__(self, coefficients, initial=(.105, 1.4)):
        super().__init__()
        self.net = mlp(6, 1)
        bounds = torch.tensor(BOUNDS[:2], dtype=torch.float32)
        normalized = (torch.tensor(initial)-bounds[:, 0])/(bounds[:, 1]-bounds[:, 0])
        self.raw_parameters = nn.Parameter(torch.logit(normalized))
        self.register_buffer("bounds", bounds)
        self.register_buffer("coefficients", torch.tensor(coefficients, dtype=torch.float32))

    def theta(self):
        dk = self.bounds[:, 0]+torch.sigmoid(self.raw_parameters)*(self.bounds[:, 1]-self.bounds[:, 0])
        return torch.cat([dk, self.coefficients])

    def forward(self, xt):
        return self.net(features(xt)).squeeze(-1)*envelope(xt)
