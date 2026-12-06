"""Plan future measurement coordinates without access to generating parameters."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .models import DeepONet
from .physics import BOUNDS
from .sensor_design import (candidate_grid, neural_sensitivities, numerical_sensitivities,
                            greedy_d_optimal, identifiability)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['neural', 'numerical'], default='neural')
    parser.add_argument('--checkpoint', default='artifacts/operator.pt')
    parser.add_argument('--nominal', type=float, nargs=2, default=[.105, 1.4])
    parser.add_argument('--source', type=float, nargs=3, required=True)
    parser.add_argument('--budget', type=int, default=8)
    parser.add_argument('--sigma', type=float, default=.01)
    parser.add_argument('--candidates', help='Optional .npy [candidates,2] finite unique coordinates')
    parser.add_argument('--output', default='outputs/sensor_plan.json')
    args = parser.parse_args()
    if (not np.isfinite(args.nominal).all() or not np.isfinite(args.source).all()
        or np.any(np.asarray(args.nominal) <= BOUNDS[:2, 0])
        or np.any(np.asarray(args.nominal) >= BOUNDS[:2, 1])
        or not np.isfinite(args.sigma) or args.sigma <= 0):
        raise ValueError('Use interior nominal parameters, finite source and positive noise scale')
    points = np.load(args.candidates, allow_pickle=False) if args.candidates else candidate_grid()
    if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
        or np.any(points < 0) or np.any(points > 1) or len(np.unique(points, axis=0)) != len(points)
        or not 2 <= args.budget <= len(points)):
        raise ValueError('Use unique candidates in [0,1]^2 and budget from 2 to candidate count')
    torch.set_num_threads(2)
    if args.method == 'neural':
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        model = DeepONet(checkpoint['width'], checkpoint['rank']).double()
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        jacobian = neural_sensitivities(model, args.nominal, args.source, points)
    else:
        jacobian = numerical_sensitivities(args.nominal, args.source, points)
    indices, scores = greedy_d_optimal(jacobian, args.budget, args.sigma)
    result = {'method': args.method, 'nominal_parameters': args.nominal, 'source': args.source,
              'noise_std': args.sigma, 'indices': indices.tolist(), 'coordinates': points[indices].tolist(),
              'regularized_logdet_history': scores.tolist(),
              'local_identifiability': identifiability(jacobian[indices], args.sigma),
              'contains_measured_values': False, 'uses_generating_parameters': False}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
