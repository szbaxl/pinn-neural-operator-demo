"""Training loops for DeepONet and the inverse PINN."""
import copy
import time
import numpy as np
import torch
from .models import DeepONet, InversePINN, pde_residual


def fit_operator(theta, coordinates, values, validation, steps=2000, physics_weight=0., seed=42, initial=None):
    torch.manual_seed(seed)
    model = DeepONet()
    if initial is not None:
        model.load_state_dict(initial)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-4)
    theta, coordinates, values = [torch.tensor(v, dtype=torch.float32) for v in (theta, coordinates, values)]
    vt, vc, vy = [torch.tensor(v, dtype=torch.float32) for v in validation]
    best, best_loss, history = None, float("inf"), []
    start = time.perf_counter()
    for step in range(steps):
        cases = torch.randperm(len(theta))[:16]
        points = torch.randperm(len(coordinates))[:192]
        data_loss = (model(theta[cases], coordinates[points])-values[cases][:, points]).square().mean()
        physics = data_loss.new_zeros(())
        if physics_weight:
            pcases = theta[torch.randint(len(theta), (128,))]
            collocation = torch.rand(128, 2, requires_grad=True)
            physics = pde_residual(model.paired(pcases, collocation), collocation, pcases).square().mean()
        loss = data_loss+physics_weight*physics
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        scheduler.step()
        if (step+1) % 100 == 0 or step == steps-1:
            with torch.no_grad():
                error = float((model(vt, vc)-vy).square().mean())
            history.append({"step": step+1, "data_mse": float(data_loss.detach()),
                            "physics_mse": float(physics.detach()), "validation_mse": error})
            if error < best_loss:
                best_loss, best = error, copy.deepcopy(model.state_dict())
            if (step+1) % 500 == 0:
                print(f"Operator physics={physics_weight:g}, step={step+1}: val RMSE={error**.5:.5f}", flush=True)
    model.load_state_dict(best)
    model.eval()
    return model, history, time.perf_counter()-start


def fit_pinn(coordinates, measurements, coefficients, steps=2500, seed=42, initial=None):
    torch.manual_seed(seed)
    model = InversePINN(coefficients, initial=(.105, 1.4) if initial is None else initial)
    obs_x = torch.tensor(coordinates, dtype=torch.float32)
    obs_y = torch.tensor(measurements, dtype=torch.float32)
    optimizer = torch.optim.Adam([{"params": model.net.parameters(), "lr": .002},
                                  {"params": [model.raw_parameters], "lr": .005}])
    history = []
    for step in range(steps):
        xt = torch.rand(256, 2, requires_grad=True)
        theta = model.theta().unsqueeze(0).expand(len(xt), -1)
        residual = pde_residual(model(xt), xt, theta)
        data_loss = (model(obs_x)-obs_y).square().mean()
        loss = data_loss*100 + residual.square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step+1) % 100 == 0 or step == steps-1:
            history.append({"step": step+1, "data_mse": float(data_loss.detach()),
                            "residual_mse": float(residual.square().mean().detach()),
                            "parameters": model.theta()[:2].detach().tolist()})
        if (step+1) % 500 == 0:
            print(f"PINN step={step+1}: D,k={history[-1]['parameters']}", flush=True)
    model.eval()
    return model, history
