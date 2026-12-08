"""Evaluate a saved forward operator on a space-time grid."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .models import DeepONet
from .physics import BOUNDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/operator.pt")
    parser.add_argument("--parameters", nargs=5, type=float, required=True, metavar=("D", "k", "a0", "a1", "a2"))
    parser.add_argument("--nx", type=int, default=129)
    parser.add_argument("--nt", type=int, default=81)
    parser.add_argument("--output", default="outputs/prediction.npz")
    args = parser.parse_args()
    if args.nx < 2 or args.nt < 2 or not np.isfinite(args.parameters).all():
        raise ValueError("Use finite parameters and grid dimensions >= 2")
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["schema"] != "D,k,a0,a1,a2":
        raise ValueError("Unsupported checkpoint schema")
    model = DeepONet(checkpoint["width"], checkpoint["rank"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    theta = np.asarray(args.parameters)
    x, t = np.linspace(0, 1, args.nx), np.linspace(0, 1, args.nt)
    xx, tt = np.meshgrid(x, t)
    coordinates = torch.tensor(np.c_[xx.ravel(), tt.ravel()], dtype=torch.float32)
    with torch.no_grad():
        field = model(torch.tensor(theta[None], dtype=torch.float32), coordinates).numpy().reshape(args.nt, args.nx)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, x=x, t=t, u=field, parameters=theta)
    print(json.dumps({"output": str(output), "field_shape": list(field.shape),
                      "inside_training_parameter_bounds": bool(np.all((theta >= BOUNDS[:, 0]) & (theta <= BOUNDS[:, 1])))}))


if __name__ == "__main__":
    main()
