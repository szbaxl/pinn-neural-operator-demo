"""Reproducible measurement design and non-Bayesian inverse validation."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .physics import observe
from .models import DeepONet
from .learning import fit_pinn
from .sensor_design import (candidate_grid, neural_sensitivities, numerical_sensitivities,
                            greedy_d_optimal, uniform_indices, identifiability, fit_numerical)


def run(args):
    if args.repeats < 2 or args.pinn_steps < 1 or not np.isfinite(args.sigma) or args.sigma <= 0:
        raise ValueError('Use repeats >= 2, positive PINN steps and positive noise')
    torch.set_num_threads(2)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    points = candidate_grid()
    uniform = uniform_indices(points, args.budget)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = DeepONet(checkpoint['width'], checkpoint['rank']).double()
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    source, nominal = np.array(args.source), np.array(args.nominal)
    start = time.perf_counter()
    neural = neural_sensitivities(model, nominal, source, points)
    numerical = numerical_sensitivities(nominal, source, points)
    refined = numerical_sensitivities(nominal, source, points, relative_step=5e-4)
    neural_choice, neural_history = greedy_d_optimal(neural, args.budget, args.sigma)
    reference_choice, reference_history = greedy_d_optimal(numerical, args.budget, args.sigma)
    choices = {'uniform': uniform, 'neural_design': neural_choice, 'numerical_design': reference_choice}
    layout_report = {name: {'indices': choice.tolist(), 'coordinates': points[choice].tolist(),
                           'neural_information': identifiability(neural[choice], args.sigma),
                           'numerical_information': identifiability(numerical[choice], args.sigma)}
                     for name, choice in choices.items()}
    report = {'configuration': vars(args), 'candidate_count': len(points), 'measurement_budget': args.budget,
              'nominal_parameters': nominal.tolist(), 'source': source.tolist(),
              'selection_uses_generating_parameters_or_measurements': False,
              'selection_parameter_scaling': 'Declared physical interval widths; no prior distribution',
              'jacobian_relative_l2_error_neural_vs_numerical': float(np.linalg.norm(neural-numerical)/np.linalg.norm(numerical)),
              'numerical_half_step_relative_change': float(np.linalg.norm(numerical-refined)/np.linalg.norm(refined)),
              'layouts': layout_report, 'repeated_inversion': {}, 'pinn': {}}
    # All layouts are fixed before generating truth/noise. None is retuned per case.
    truths = np.array([[.07, 1.8], [.045, 2.2], [.15, .6]])
    rng = np.random.default_rng(args.seed)
    noise = rng.normal(0, args.sigma, (len(truths), args.repeats, len(points)))
    clean = np.stack([observe(np.r_[truth, source], points, nx=129) for truth in truths])
    estimates, counts, success = {}, {}, {}
    for name, choice in choices.items():
        estimates[name] = np.empty((len(truths), args.repeats, 2))
        counts[name] = np.empty((len(truths), args.repeats), dtype=int)
        success[name] = np.zeros((len(truths), args.repeats), dtype=bool)
        for case, truth in enumerate(truths):
            for repeat in range(args.repeats):
                measured = clean[case, choice]+noise[case, repeat, choice]
                prediction, diagnostics = fit_numerical(points[choice], measured, source, args.sigma, initial=nominal)
                estimates[name][case, repeat] = prediction
                counts[name][case, repeat] = diagnostics['solver_calls']
                success[name][case, repeat] = diagnostics['success']
            print(f'Sensor validation {name}: case {case+1}/{len(truths)}, {args.repeats} noisy inversions', flush=True)
        error = estimates[name]-truths[:, None]
        report['repeated_inversion'][name] = {
            'parameter_rmse': np.sqrt(np.mean(error**2, axis=(0, 1))).tolist(),
            'mean_relative_parameter_error_pct': (100*np.mean(np.abs(error)/truths[:, None], axis=(0, 1))).tolist(),
            'per_case_rmse': np.sqrt(np.mean(error**2, axis=1)).tolist(),
            'optimizer_success_fraction': float(success[name].mean()),
            'numerical_solver_calls': int(counts[name].sum())}
    # Actual PINN use at one common noise realization; it receives no true D,k.
    query_x, query_t = np.meshgrid([.15, .35, .55, .75, .85], [.125, .375, .625, .875])
    validation_points = np.c_[query_x.ravel(), query_t.ravel()]
    validation_truth = observe(np.r_[truths[0], source], validation_points, nx=129)
    pinn_parameters = []
    for name, choice in choices.items():
        measured = clean[0, choice]+noise[0, 0, choice]
        print(f'Fitting PINN on {name} sensors', flush=True)
        pinn, history = fit_pinn(points[choice], measured, source, steps=args.pinn_steps,
                                  seed=args.seed, initial=nominal.tolist())
        parameters = pinn.theta()[:2].detach().numpy()
        with torch.no_grad():
            predicted = pinn(torch.tensor(validation_points, dtype=torch.float32)).numpy()
        replay = observe(np.r_[parameters, source], validation_points, nx=129)
        report['pinn'][name] = {'parameters': parameters.tolist(), 'true_parameters': truths[0].tolist(),
            'relative_parameter_error_pct': (100*np.abs(parameters-truths[0])/truths[0]).tolist(),
            'unseen_point_neural_field_rmse': float(np.mean((predicted-validation_truth)**2)**.5),
            'unseen_point_numerical_replay_rmse': float(np.mean((replay-validation_truth)**2)**.5),
            'final_loss_components': history[-1]}
        pinn_parameters.append(parameters)
        np.savez_compressed(output/f'{name}_observations.npz', coordinates=points[choice], measurements=measured)
        torch.save({'state_dict': pinn.state_dict(), 'coefficients': source.tolist()}, output/f'{name}_pinn.pt')
    report['total_seconds'] = time.perf_counter()-start
    report['checkpoint_sha256'] = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    report['torch'] = str(torch.__version__)
    np.savez_compressed(output/'results.npz', candidate_points=points, neural_jacobian=neural,
        numerical_jacobian=numerical, true_parameters=truths, noise=noise, clean=clean,
        **{f'{name}_indices': values for name, values in choices.items()},
        **{f'{name}_estimates': values for name, values in estimates.items()},
        **{f'{name}_solver_calls': values for name, values in counts.items()},
        **{f'{name}_success': values for name, values in success.items()},
        neural_design_logdet=neural_history, numerical_design_logdet=reference_history,
        pinn_parameters=np.asarray(pinn_parameters), validation_coordinates=validation_points)
    (output/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    from .sensor_figures import create_figures
    create_figures(output)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='artifacts/operator.pt')
    parser.add_argument('--nominal', type=float, nargs=2, default=[.105, 1.4])
    parser.add_argument('--source', type=float, nargs=3, default=[2.1, .15, -.12])
    parser.add_argument('--budget', type=int, default=8)
    parser.add_argument('--sigma', type=float, default=.01)
    parser.add_argument('--repeats', type=int, default=24)
    parser.add_argument('--pinn-steps', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--output', default='outputs/sensor_design')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
