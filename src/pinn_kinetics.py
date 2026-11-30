"""Physics-informed ODE residual and hybrid loss utilities for bioprocess kinetics.

All quantities use SI units:
- Substrate S, Biomass X: kg COD / m^3
- Time t: d
- Specific growth rate mu_max: d^-1
- Half-saturation constant K_s: kg COD / m^3
- Yield coefficient Y: kg COD_X / kg COD_S
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class MonodParams:
    """Monod kinetic parameters for anaerobic substrate consumption."""

    mu_max_d_inv: float
    k_s_kg_m3: float
    yield_x_s: float


def monod_uptake_rate(substrate_kg_m3: float, biomass_kg_m3: float, params: MonodParams) -> float:
    """Compute substrate uptake rate r_S = (mu_max * S / (K_s + S)) * (X / Y) [kg/(m^3*d)]."""
    s_pos = max(substrate_kg_m3, 0.0)
    mu = params.mu_max_d_inv * s_pos / (params.k_s_kg_m3 + s_pos)
    return (mu * biomass_kg_m3) / params.yield_x_s


def ode_residual_mse(
    times_d: Sequence[float],
    s_pred: Sequence[float],
    x_pred: Sequence[float],
    params: MonodParams,
) -> float:
    """Compute mean squared ODE residual of dS/dt + r_S(S, X) = 0 via central differences."""
    n = len(times_d)
    if n < 3 or len(s_pred) != n or len(x_pred) != n:
        raise ValueError("times_d, s_pred, and x_pred must have equal length >= 3.")

    sq_err = 0.0
    for i in range(1, n - 1):
        dt = times_d[i + 1] - times_d[i - 1]
        ds_dt = (s_pred[i + 1] - s_pred[i - 1]) / dt
        r_s = monod_uptake_rate(s_pred[i], x_pred[i], params)
        residual = ds_dt + r_s
        sq_err += residual * residual
    return sq_err / (n - 2)


def hybrid_pinn_loss(
    s_obs: Sequence[float],
    s_pred: Sequence[float],
    times_d: Sequence[float],
    x_pred: Sequence[float],
    params: MonodParams,
    *,
    lambda_phys: float = 1.0,
    lambda_pos: float = 10.0,
) -> dict[str, float]:
    """Compute total PINN loss = L_data + lambda_phys * L_ode + lambda_pos * L_nonneg."""
    n = len(s_obs)
    data_mse = sum((o - p) ** 2 for o, p in zip(s_obs, s_pred)) / n
    phys_mse = ode_residual_mse(times_d, s_pred, x_pred, params)
    pos_pen = sum(min(p, 0.0) ** 2 for p in s_pred) / n
    total = data_mse + lambda_phys * phys_mse + lambda_pos * pos_pen
    return {
        "loss_data": data_mse,
        "loss_phys": phys_mse,
        "loss_nonneg": pos_pen,
        "loss_total": total,
    }


if __name__ == "__main__":
    params = MonodParams(mu_max_d_inv=0.4, k_s_kg_m3=2.0, yield_x_s=0.1)
    times = [0.0, 0.5, 1.0, 1.5, 2.0]
    s_traj = [10.0, 8.4, 6.9, 5.5, 4.2]
    x_traj = [0.8, 0.96, 1.11, 1.25, 1.38]
    losses = hybrid_pinn_loss(s_traj, s_traj, times, x_traj, params)
    print("Bioprocess PINN Residual Diagnostics")
    for k, v in losses.items():
        print(f"  {k}: {v:.6f}")
