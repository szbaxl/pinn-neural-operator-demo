"""Permutation-invariant parameter estimation from sparse observation sets."""
from dataclasses import dataclass
from itertools import chain
import numpy as np
import torch
from torch import nn
from .models import DeepONet, features
from .physics import BOUNDS

SCHEMA = "sensor-set inverse v1: unordered (x,t,u), source, sigma -> D,k,u(x,t)"


@dataclass(frozen=True)
class SensorBatch:
    coordinates: torch.Tensor
    measurements: torch.Tensor
    mask: torch.Tensor
    source: torch.Tensor
    sigma: torch.Tensor

    def select(self, index):
        return SensorBatch(*(getattr(self, name)[index] for name in self.__dataclass_fields__))

    def to(self, **kwargs):
        values = [getattr(self, name).to(**kwargs) for name in self.__dataclass_fields__]
        values[2] = values[2].bool()
        return SensorBatch(*values)

    def repeat_interleave(self, repeats):
        return SensorBatch(*(getattr(self, name).repeat_interleave(repeats, dim=0)
                             for name in self.__dataclass_fields__))


def make_sensor_batch(coordinates, measurements, source, sigma):
    """Pack single or ragged observation sets; zero padding is marked invalid."""
    try:
        dense = np.asarray(coordinates)
    except ValueError:
        dense = None
    if dense is not None and dense.ndim == 2:
        coordinates = dense
        coordinates, measurements = [coordinates], [measurements]
    if not len(coordinates) or len(coordinates) != len(measurements):
        raise ValueError("Expected matching, nonempty observation sets")
    pairs = []
    for points, values in zip(coordinates, measurements):
        points, values = np.asarray(points), np.asarray(values)
        if points.ndim != 2 or points.shape[1] != 2 or not len(points) or values.shape != (len(points),):
            raise ValueError("Each set needs coordinates[points,2] and measurements[points]")
        if not np.isfinite(points).all() or not np.isfinite(values).all() or np.any(points < 0) or np.any(points > 1):
            raise ValueError("Finite observation coordinates must lie in [0,1]^2")
        pairs.append((points, values))
    batch, size = len(pairs), max(len(points) for points, _ in pairs)
    coefficients = np.asarray(source)
    if coefficients.shape == (3,):
        coefficients = np.broadcast_to(coefficients, (batch, 3))
    noise = np.broadcast_to(np.asarray(sigma), (batch,))
    if coefficients.shape != (batch, 3) or not np.isfinite(coefficients).all() or not np.isfinite(noise).all() or np.any(noise <= 0):
        raise ValueError("Expected finite source[batch,3] and positive sigma[batch]")
    points, values = np.zeros((batch, size, 2), np.float32), np.zeros((batch, size), np.float32)
    mask = np.zeros((batch, size), bool)
    for i, (xy, y) in enumerate(pairs):
        points[i, :len(y)], values[i, :len(y)], mask[i, :len(y)] = xy, y, True
    return SensorBatch(torch.tensor(points), torch.tensor(values), torch.tensor(mask),
                       torch.tensor(coefficients.copy(), dtype=torch.float32),
                       torch.tensor(noise.copy(), dtype=torch.float32))


class SensorInverse(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        if width < 1:
            raise ValueError("Encoder width must be positive")
        self.width = width
        self.point_encoder = nn.Sequential(nn.Linear(11, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.parameter_head = nn.Sequential(nn.Linear(2*width+5, width), nn.SiLU(),
                                             nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        self.decoder = DeepONet()
        self.register_buffer("bounds", torch.tensor(BOUNDS, dtype=torch.float32))

    def encoder_parameters(self):
        return chain(self.point_encoder.parameters(), self.parameter_head.parameters())

    def parameters_from_observations(self, batch):
        mask = batch.mask
        if mask.dtype != torch.bool or mask.ndim != 2 or batch.coordinates.shape != (*mask.shape, 2) or batch.measurements.shape != mask.shape:
            raise ValueError("Invalid sensor batch shapes or mask dtype")
        counts = mask.sum(1, keepdim=True)
        if torch.any(counts == 0):
            raise ValueError("Every case needs at least one valid observation")
        # Sanitize before encoding: masked NaNs must not enter activations or gradients.
        points = torch.where(mask[..., None], batch.coordinates, 0.)
        measured = torch.where(mask, batch.measurements, 0.)
        scaled_source = 2*(batch.source-self.bounds[2:, 0])/(self.bounds[2:, 1]-self.bounds[2:, 0])-1
        context = torch.cat([scaled_source, torch.log(batch.sigma[:, None]/.02)], -1)
        tokens = torch.cat([features(points), measured[..., None], context[:, None].expand(-1, mask.shape[1], -1)], -1)
        encoded = self.point_encoder(tokens)
        mean = torch.where(mask[..., None], encoded, 0.).sum(1)/counts
        maximum = encoded.masked_fill(~mask[..., None], -torch.inf).amax(1)
        pooled = torch.cat([mean, maximum, context, torch.log1p(counts)/np.log(25.)], -1)
        unit = self.parameter_head(pooled).sigmoid()
        return self.bounds[:2, 0]+unit*(self.bounds[:2, 1]-self.bounds[:2, 0])

    def theta(self, batch):
        return torch.cat([self.parameters_from_observations(batch), batch.source], -1)

    def forward(self, batch, coordinates):
        return self.decoder(self.theta(batch), coordinates)

    def at_observations(self, batch):
        size = batch.mask.shape[1]
        points = torch.where(batch.mask[..., None], batch.coordinates, 0.)
        values = self.decoder.paired(self.theta(batch).repeat_interleave(size, 0), points.reshape(-1, 2))
        return values.reshape(batch.mask.shape)

    def observation_loss(self, batch):
        prediction = torch.where(batch.mask, self.at_observations(batch), 0.)
        measured = torch.where(batch.mask, batch.measurements, 0.)
        return ((prediction-measured).square().sum(1)/batch.mask.sum(1)).mean()

    def paired(self, batch, coordinates):
        theta = self.theta(batch)
        return self.decoder.paired(theta, coordinates), theta


def save_sensor_inverse(model, path, **metadata):
    torch.save({"schema": SCHEMA, "width": model.width, "state_dict": model.state_dict(),
                "training_points": [4, 24], "coordinate_window": [[.1, .9], [.1, 1.]],
                "noise_range": [.01, .03], "metadata": metadata}, path)


def load_sensor_inverse(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Unsupported sensor-set inverse checkpoint")
    model = SensorInverse(checkpoint["width"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def training_domain(batch, checkpoint):
    counts = batch.mask.sum(1)
    lower, upper = checkpoint["training_points"]
    window = batch.coordinates.new_tensor(checkpoint["coordinate_window"])
    positions = ((batch.coordinates >= window[:, 0]-1e-7) & (batch.coordinates <= window[:, 1]+1e-7)).all(-1)
    source_bounds = batch.source.new_tensor(BOUNDS[2:])
    return {"measurement_count": bool(((counts >= lower) & (counts <= upper)).all()),
            "coordinates": bool((positions | ~batch.mask).all()),
            "source": bool(((batch.source >= source_bounds[:, 0]) & (batch.source <= source_bounds[:, 1])).all()),
            "noise": bool(((batch.sigma >= checkpoint["noise_range"][0]-1e-7) &
                           (batch.sigma <= checkpoint["noise_range"][1]+1e-7)).all())}
