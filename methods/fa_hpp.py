"""Fluid Approximation under Homogeneous Poisson Process (FA-HPP) baseline.

Solves the steady-state fluid linear program (Section 6.3 / Appendix A) using
SciPy's HiGHS solver (no commercial solver license required) and recovers the
stationary dispatching probability matrix delta_ij and relocation matrices
phi_E, phi_P for any custom instance provided via JSON config.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

try:
    from methods.config_loader import (
        InstanceConfig,
        compute_matched_hpp_rates,
        load_instance_config,
    )
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from methods.config_loader import (
        InstanceConfig,
        compute_matched_hpp_rates,
        load_instance_config,
    )


def compute_od_fares_and_costs(
    config: InstanceConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute OD trip revenues (gamma) and relocation costs (beta >= 0)."""
    means_sec = np.asarray(config.travel_matrix, dtype=float) * 60.0
    distance_km = config.pricing.average_speed_kmh * (means_sec / 3600.0)
    fare_e = config.pricing.express_base_fare + config.pricing.express_rate_per_km * distance_km
    fare_p = config.pricing.premium_base_fare + config.pricing.premium_rate_per_km * distance_km
    cost_e = config.pricing.relocation_cost_factor * fare_e
    cost_p = config.pricing.relocation_cost_factor * fare_p
    np.fill_diagonal(cost_e, 0.0)
    np.fill_diagonal(cost_p, 0.0)
    return fare_e, fare_p, cost_e, cost_p


def compute_od_type_probabilities(
    config: InstanceConfig,
    fare_e: np.ndarray,
    fare_p: np.ndarray,
    cost_e: np.ndarray,
    cost_p: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute OD-specific (q_E, q_D, q_P) from the bounded-rationality model.

    If config.passenger_choice.type_probabilities is explicitly specified as
    [q_E, q_D, q_P], those uniform probabilities are used instead.
    """
    n = config.n_nodes
    choice = config.passenger_choice

    if choice.type_probabilities is not None:
        q_e_val, q_d_val, q_p_val = map(float, choice.type_probabilities)
        if min(q_e_val, q_d_val, q_p_val) < 0.0 or not np.isclose(q_e_val + q_d_val + q_p_val, 1.0):
            raise ValueError("passenger_choice.type_probabilities must be nonnegative and sum to 1.")
        return (
            np.full((n, n), q_e_val, dtype=float),
            np.full((n, n), q_d_val, dtype=float),
            np.full((n, n), q_p_val, dtype=float),
        )

    c_e = fare_e + cost_e
    c_p = fare_p + cost_p
    quality_gap = choice.quality_premium - choice.quality_express
    if quality_gap <= 0.0:
        raise ValueError("passenger_choice.quality_premium must exceed quality_express.")

    fare_gap = c_p - c_e
    theta_e = np.maximum(0.0, (fare_gap - choice.behavioral_epsilon) / quality_gap)
    theta_p = np.maximum(0.0, (fare_gap + choice.behavioral_epsilon) / quality_gap)

    q_e = np.zeros((n, n), dtype=float)
    q_p = np.zeros((n, n), dtype=float)
    pos_e = theta_e > 0.0
    pos_p = theta_p > 0.0
    q_e[pos_e] = norm.cdf((np.log(theta_e[pos_e]) - choice.log_theta_mean) / choice.log_theta_sd)
    q_p[pos_p] = 1.0 - norm.cdf((np.log(theta_p[pos_p]) - choice.log_theta_mean) / choice.log_theta_sd)
    q_p[~pos_p] = 1.0
    q_d = np.clip(1.0 - q_e - q_p, 0.0, 1.0)
    return q_e, q_d, q_p


def validate_fluid_policy(matrices: Dict[str, Any], n: int) -> Dict[str, Any]:
    delta = np.asarray(matrices["delta_ij"], dtype=float)
    if delta.shape != (n, n) or not np.isfinite(delta).all():
        raise ValueError("Invalid delta_ij dimensions or values.")
    if delta.min() < -1e-6 or delta.max() > 1.0 + 1e-6:
        raise ValueError("Fluid dispatching probabilities out of [0, 1].")
    matrices["delta_ij"] = np.clip(delta, 0.0, 1.0).tolist()

    for kind in ("E", "P"):
        phi = np.asarray(matrices[f"phi_{kind}"], dtype=float)
        if phi.shape != (n, n) or not np.isfinite(phi).all() or phi.min() < -1e-6:
            raise ValueError(f"Invalid fluid relocation matrix phi_{kind}.")
        if not np.allclose(phi.sum(axis=1), 1.0, rtol=0.0, atol=1e-6):
            raise ValueError(f"Rows of phi_{kind} must sum to 1.")
        phi = np.maximum(phi, 0.0)
        phi /= phi.sum(axis=1, keepdims=True)
        matrices[f"phi_{kind}"] = phi.tolist()
    return matrices


def solve_fa_hpp(config: InstanceConfig) -> Dict[str, Any]:
    """Solve the matched FA-HPP linear program and recover stationary policies."""
    n = config.n_nodes
    total_fleet = config.express_num + config.premium_num
    means_sec = np.asarray(config.travel_matrix, dtype=float) * 60.0
    mu = 1.0 / means_sec

    arrival_rates = compute_matched_hpp_rates(config.nhpp_parameters, n, config.horizon_seconds)
    arrival_per_vehicle = arrival_rates / float(total_fleet)

    fare_e, fare_p, cost_e, cost_p = compute_od_fares_and_costs(config)
    q_e, q_d, q_p = compute_od_type_probabilities(config, fare_e, fare_p, cost_e, cost_p)

    a_e = np.arange(n)
    a_p = np.arange(n, 2 * n)
    a_ep = np.arange(2 * n, 3 * n)
    offset = 3 * n
    f_e = np.arange(offset, offset + n * n).reshape(n, n); offset += n * n
    f_p = np.arange(offset, offset + n * n).reshape(n, n); offset += n * n
    r_e = np.arange(offset, offset + n * n).reshape(n, n); offset += n * n
    r_p = np.arange(offset, offset + n * n).reshape(n, n); offset += n * n
    dimension = offset

    objective = np.zeros(dimension, dtype=float)
    objective[f_e] = -fare_e * mu
    objective[f_p] = -fare_p * mu
    objective[r_e] = cost_e * mu
    objective[r_p] = cost_p * mu

    equalities, eq_rhs, inequalities, ub_rhs = [], [], [], []

    def new_row() -> np.ndarray:
        return np.zeros(dimension, dtype=float)

    def add_eq(row: np.ndarray, rhs: float = 0.0) -> None:
        equalities.append(row)
        eq_rhs.append(rhs)

    def add_ub(row: np.ndarray, rhs: float = 0.0) -> None:
        inequalities.append(row)
        ub_rhs.append(rhs)

    for i in range(n):
        row = new_row(); row[a_e[i]] = 1.0; row[a_ep[i]] = -1.0; add_ub(row)
        row = new_row(); row[a_p[i]] = 1.0; row[a_ep[i]] = -1.0; add_ub(row)
        row = new_row(); row[a_ep[i]] = 1.0; row[a_e[i]] = -1.0; row[a_p[i]] = -1.0; add_ub(row)

    for occupied, relocating, count in ((f_e, r_e, config.express_num), (f_p, r_p, config.premium_num)):
        row = new_row()
        row[occupied] = 1.0
        row[relocating] = 1.0
        add_eq(row, count / float(total_fleet))
        for i in range(n):
            row = new_row()
            for j in range(n):
                row[occupied[i, j]] += mu[i, j]
                row[occupied[j, i]] -= mu[j, i]
                if j != i:
                    row[relocating[i, j]] += mu[i, j]
                    row[relocating[j, i]] -= mu[j, i]
            add_eq(row)

    for i in range(n):
        for j in range(n):
            rate = arrival_per_vehicle[i, j]
            qe, qd, qp = q_e[i, j], q_d[i, j], q_p[i, j]

            row = new_row()
            row[f_e[i, j]] = mu[i, j]
            row[f_p[i, j]] = mu[i, j]
            row[a_e[i]] = -rate * qe
            row[a_p[i]] = -rate * qp
            row[a_ep[i]] = -rate * qd
            add_eq(row)

            row = new_row()
            row[f_e[i, j]] = -mu[i, j]
            row[a_e[i]] = rate * qe
            row[a_ep[i]] = rate * qd
            row[a_p[i]] = -rate * qd
            add_ub(row)

            row = new_row()
            row[f_p[i, j]] = -mu[i, j]
            row[a_p[i]] = rate * qp
            row[a_ep[i]] = rate * qd
            row[a_e[i]] = -rate * qd
            add_ub(row)

            row = new_row()
            row[f_e[i, j]] = mu[i, j]
            row[a_e[i]] = -rate * (qe + qd)
            add_ub(row)

            row = new_row()
            row[f_p[i, j]] = mu[i, j]
            row[a_p[i]] = -rate * (qp + qd)
            add_ub(row)

    bounds = [(0.0, 1.0)] * (3 * n) + [(0.0, None)] * (4 * n * n)

    def _solve():
        res = linprog(
            objective,
            A_ub=np.asarray(inequalities, dtype=float),
            b_ub=np.asarray(ub_rhs, dtype=float),
            A_eq=np.asarray(equalities, dtype=float),
            b_eq=np.asarray(eq_rhs, dtype=float),
            bounds=bounds,
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not res.success:
            raise RuntimeError(f"Fluid LP failed: {res.message}")
        return res

    result = _solve()

    def _relocation_matrices(x: np.ndarray):
        mats = []
        for occupied, relocating in ((f_e, r_e), (f_p, r_p)):
            phi = np.zeros((n, n), dtype=float)
            for i in range(n):
                incoming = float(np.sum(mu[:, i] * x[occupied[:, i]]))
                outgoing = np.array([mu[i, j] * x[relocating[i, j]] if j != i else 0.0 for j in range(n)])
                if incoming > 1e-12:
                    phi[i] = outgoing / incoming
                elif outgoing.sum() > 1e-10:
                    phi[i, i] = -1.0
                    mats.append(phi)
                    break
                phi[i, i] = 1.0 - phi[i].sum()
            else:
                mats.append(phi)
        return mats

    phis = _relocation_matrices(result.x)
    one_hop_added = any(phi.min() < -1e-6 for phi in phis)
    if one_hop_added:
        for occupied, relocating in ((f_e, r_e), (f_p, r_p)):
            for i in range(n):
                row = new_row()
                for j in range(n):
                    row[occupied[j, i]] -= mu[j, i]
                    if i != j:
                        row[relocating[i, j]] += mu[i, j]
                add_ub(row)
        result = _solve()
        phis = _relocation_matrices(result.x)

    x = result.x
    delta = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            rate = arrival_per_vehicle[i, j]
            qe, qd = q_e[i, j], q_d[i, j]
            numerator = (
                mu[i, j] * x[f_e[i, j]]
                - rate * qe * x[a_e[i]]
                - rate * qd * (x[a_ep[i]] - x[a_p[i]])
            )
            denominator = rate * qd * (x[a_e[i]] + x[a_p[i]] - x[a_ep[i]])
            if denominator > 1e-12:
                delta[i, j] = numerator / denominator

    max_eq = float(np.max(np.abs(np.asarray(equalities) @ x - np.asarray(eq_rhs))))
    max_ub = float(max(0.0, np.max(np.asarray(inequalities) @ x - np.asarray(ub_rhs))))
    if max(max_eq, max_ub) > 1e-7:
        raise RuntimeError(f"Fluid LP constraint residual too large: eq={max_eq}, ub={max_ub}")

    matrices = {
        "method": "FA-HPP",
        "solver": "scipy.optimize.linprog/HiGHS",
        "solver_message": result.message,
        "fleet": {"express_num": config.express_num, "premium_num": config.premium_num},
        "horizon_seconds": config.horizon_seconds,
        "steady_state_profit_per_second": float(-result.fun * total_fleet),
        "steady_state_profit_over_horizon": float(-result.fun * total_fleet * config.horizon_seconds),
        "single_relocation_feasibility_constraints_added": one_hop_added,
        "max_equality_residual": max_eq,
        "max_inequality_violation": max_ub,
        "delta_ij": delta.tolist(),
        "phi_E": phis[0].tolist(),
        "phi_P": phis[1].tolist(),
        "average_arrival_rates_per_second": arrival_rates.tolist(),
        "od_type_probabilities": {
            "q_E": q_e.tolist(),
            "q_D": q_d.tolist(),
            "q_P": q_p.tolist(),
        },
    }
    return validate_fluid_policy(matrices, n)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Solve the FA-HPP fluid approximation baseline.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/sample_instance.json",
        help="Path to the instance JSON config file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/fa_hpp",
        help="Directory to write fluid_policy.json and fluid_policy.npz.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Solve and print summary without writing output files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_instance_config(args.config)
    result = solve_fa_hpp(config)

    print(
        f"[FA-HPP] Solved ({result['solver_message']}) | "
        f"n_nodes={config.n_nodes} | fleet=(E={config.express_num}, P={config.premium_num}) | "
        f"steady_state_profit/horizon={result['steady_state_profit_over_horizon']:.2f} | "
        f"max_eq={result['max_equality_residual']:.2e}"
    )

    if not args.no_save:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "fluid_policy.json"
        npz_path = out_dir / "fluid_policy.npz"
        json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        np.savez(
            npz_path,
            delta_ij=np.asarray(result["delta_ij"], dtype=float),
            phi_E=np.asarray(result["phi_E"], dtype=float),
            phi_P=np.asarray(result["phi_P"], dtype=float),
        )
        print(f"[FA-HPP] Saved policy matrices to {json_path} and {npz_path}")


if __name__ == "__main__":
    main()
