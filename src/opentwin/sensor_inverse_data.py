"""Independent PDE fields and random observation layouts for inverse learning."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn.functional import grid_sample
from .physics import sample_parameters, solve
from .sensor_inverse import SensorBatch


def field_dataset(path, counts=(1536, 192, 64), seed=20261208):
    if len(counts) != 3 or min(counts) < 1:
        raise ValueError("Expected positive train, validation and test sizes")
    path = Path(path)
    signature = {"version": 1, "counts": list(counts), "seed": seed,
                 "space_nodes": {"train": 65, "validation": 65, "test": 129}, "time_nodes": 41}
    start = time.perf_counter()
    if path.exists():
        with np.load(path, allow_pickle=False) as cached:
            if json.loads(str(cached["signature"])) != signature:
                raise ValueError("Cached fields use a different configuration; select another output directory")
            arrays = {key: cached[key] for key in cached.files if key != "signature"}
        generated = False
    else:
        arrays = {}
        for i, (split, count) in enumerate(zip(("train", "validation", "test"), counts)):
            theta = sample_parameters(count, seed+i).astype(np.float32)
            nx = signature["space_nodes"][split]
            arrays[split+"_theta"] = theta
            arrays[split+"_fields"] = np.stack([solve(row, nx=nx)[2] for row in theta]).astype(np.float32)
            print(f"Generated {split}: {count} fields on {nx} spatial nodes", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, signature=json.dumps(signature, sort_keys=True), **arrays)
        generated = True
    data = {}
    for i, (split, count) in enumerate(zip(("train", "validation", "test"), counts)):
        theta, fields = arrays[split+"_theta"], arrays[split+"_fields"]
        if fields.shape != (count, 41, signature["space_nodes"][split]) or not np.isfinite(fields).all():
            raise ValueError("Invalid cached field array")
        if not np.array_equal(theta, sample_parameters(count, seed+i).astype(np.float32)):
            raise ValueError("Cached parameters differ from their declared seed")
        data[split] = {"theta": torch.tensor(theta), "fields": torch.tensor(fields)}
    return data, {"signature": signature, "generated": generated, "seconds": time.perf_counter()-start,
                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def sample_batch(data, index, generator, minimum=4, maximum=24, sigma=None):
    if minimum < 1 or maximum < minimum or (sigma is not None and (not np.isfinite(sigma) or sigma <= 0)):
        raise ValueError("Expected a positive point-count interval and noise scale")
    fields, theta = data["fields"][index], data["theta"][index]
    count = len(theta)
    coordinates = torch.rand(count, maximum, 2, generator=generator)
    coordinates = coordinates*torch.tensor([.8, .9])+torch.tensor([.1, .1])
    clean = grid_sample(fields[:, None], (2*coordinates-1)[:, :, None],
                        mode="bilinear", align_corners=True).reshape(count, maximum)
    sizes = torch.randint(minimum, maximum+1, (count, 1), generator=generator)
    mask = torch.arange(maximum)[None] < sizes
    noise = torch.exp(torch.rand(count, generator=generator)*np.log(3)+np.log(.01)) if sigma is None else torch.full((count,), sigma)
    measured = clean+torch.randn(clean.shape, generator=generator)*noise[:, None]
    return SensorBatch(coordinates, measured, mask, theta[:, 2:], noise)
