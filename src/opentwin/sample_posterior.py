"""Sample physical parameters from the conditional flow."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .conditional_flow import conditions, load_posterior, observation_layout
from .physics import BOUNDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="artifacts/conditional_flow.pt")
    parser.add_argument("--observations", required=True, help=".npz with coordinates[20,2], measurements[20]")
    parser.add_argument("--source", type=float, nargs=3, required=True, metavar=("a0", "a1", "a2"))
    parser.add_argument("--sigma", type=float, required=True)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/generated_posterior.npz")
    args = parser.parse_args()
    torch.set_num_threads(2)
    observations = np.load(args.observations, allow_pickle=False)
    if observations["coordinates"].shape != (20, 2) or not np.allclose(observations["coordinates"], observation_layout(), atol=1e-8):
        raise ValueError("Observation coordinates/order differ from the trained 20-sensor geometry")
    if observations["measurements"].shape != (20,):
        raise ValueError("Expected exactly 20 finite measurements")
    if not .01 <= args.sigma <= .03 or np.any(np.asarray(args.source) < BOUNDS[2:, 0]) or np.any(np.asarray(args.source) > BOUNDS[2:, 1]):
        raise ValueError("Source or noise lies outside the trained conditional domain")
    model, _ = load_posterior(args.checkpoint)
    condition = torch.tensor(conditions(observations["measurements"][None], args.source, args.sigma))
    samples = model.sample(condition, args.samples, generator=torch.Generator().manual_seed(args.seed)).numpy()[0]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, samples=samples, source=args.source, sigma=args.sigma,
                        coordinates=observations["coordinates"], measurements=observations["measurements"])
    print(json.dumps({"output": str(output), "sample_shape": list(samples.shape),
                      "mean": samples.mean(0).tolist(), "interval_95": np.quantile(samples, [.025, .975], axis=0).T.tolist()}))


if __name__ == "__main__":
    main()
