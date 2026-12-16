"""Unified JSON configuration interface for custom networks and demand datasets.

Users can replace the provided sample JSON with their own travel-time matrix,
OD arrival intensities (either degree-3 NHPP polynomials or a constant OD rate
matrix), fleet composition, pricing, bounded-rationality choice parameters, and
training hyperparameters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


DEFAULT_BETA_PER_SECOND = -math.log(0.99) / 60.0


@dataclass
class PricingConfig:
    express_base_fare: float = 10.0
    premium_base_fare: float = 15.0
    express_rate_per_km: float = 2.4
    premium_rate_per_km: float = 3.6
    average_speed_kmh: float = 25.0
    relocation_cost_factor: float = 0.2


@dataclass
class PassengerChoiceConfig:
    behavioral_epsilon: float = 4.0
    log_theta_mean: float = -1.7
    log_theta_sd: float = 0.6
    quality_express: float = 60.0
    quality_premium: float = 100.0
    # Optional explicit override [q_E, q_D, q_P] for FA-HPP only when desired.
    type_probabilities: Optional[List[float]] = None


@dataclass
class TrainingConfig:
    num_episodes: int = 100
    learning_rate: float = 3e-4
    beta_per_second: float = DEFAULT_BETA_PER_SECOND
    smooth_l1_beta: float = 500.0
    grad_clip_norm: float = 1.0
    hidden_dims: Tuple[int, ...] = (256, 256, 256, 128)
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.999970127261722
    buffer_capacity: int = 50000
    batch_size: int = 64
    target_update_freq: int = 100
    tau: float = 0.005
    save_freq: int = 50
    log_freq: int = 1
    shared_vehicle_encoding: bool = True
    gpu_replay: bool = True
    cuda_graphs: bool = True


@dataclass
class InstanceConfig:
    n_nodes: int
    zone_ids: List[Any]
    horizon_seconds: float
    window_start_minutes: float
    express_num: int
    premium_num: int
    travel_matrix: np.ndarray  # shape (n_nodes, n_nodes), mean minutes
    nhpp_parameters: Dict[Tuple[int, int], Tuple[np.ndarray, float]]
    pricing: PricingConfig = field(default_factory=PricingConfig)
    passenger_choice: PassengerChoiceConfig = field(default_factory=PassengerChoiceConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    description: str = ""
    source_path: Optional[str] = None


def integrate_positive_polynomial(coefficients: np.ndarray, horizon: float) -> float:
    """Integrate max(0, sum_k c_k t^k) over [0, horizon]."""
    poly = np.polynomial.Polynomial(np.asarray(coefficients, dtype=float))
    roots = poly.roots()
    points = [0.0, float(horizon)]
    points.extend(
        float(r.real)
        for r in roots
        if abs(r.imag) < 1e-7 and 0.0 < float(r.real) < float(horizon)
    )
    points = sorted(set(points))
    integral = poly.integ()
    total = sum(
        float(integral(right) - integral(left))
        for left, right in zip(points[:-1], points[1:])
        if float(poly((left + right) / 2.0)) > 0.0
    )
    return max(0.0, total)


def compute_matched_hpp_rates(
    nhpp_parameters: Dict[Tuple[int, int], Tuple[np.ndarray, float]],
    n_nodes: int,
    horizon_seconds: float,
) -> np.ndarray:
    """Return average per-second arrival rate matrix matched to NHPP demand."""
    rates = np.zeros((n_nodes, n_nodes), dtype=float)
    for (i, j), (coeff, _) in nhpp_parameters.items():
        rates[i, j] = integrate_positive_polynomial(coeff, horizon_seconds) / float(horizon_seconds)
    return rates


def _parse_demand(raw_demand: Dict[str, Any], n_nodes: int, horizon_seconds: float) -> Dict[Tuple[int, int], Tuple[np.ndarray, float]]:
    mode = str(raw_demand.get("mode", "nhpp_polynomial")).strip().lower()
    params: Dict[Tuple[int, int], Tuple[np.ndarray, float]] = {}

    if mode == "nhpp_polynomial":
        entries = raw_demand.get("polynomial_od_entries")
        if not isinstance(entries, list) or not entries:
            raise ValueError("demand.polynomial_od_entries must be a non-empty list.")
        for entry in entries:
            i = int(entry["origin"])
            j = int(entry["destination"])
            if not (0 <= i < n_nodes and 0 <= j < n_nodes):
                raise ValueError(f"OD ({i}, {j}) out of range for n_nodes={n_nodes}.")
            coeffs = list(entry["coeffs"])
            if len(coeffs) < 4:
                coeffs = coeffs + [0.0] * (4 - len(coeffs))
            if len(coeffs) != 4:
                raise ValueError(f"OD ({i}, {j}) coeffs must have at most 4 terms [a0, a1, a2, a3].")
            coeff_arr = np.asarray(coeffs, dtype=float)
            if not np.all(np.isfinite(coeff_arr)):
                raise ValueError(f"OD ({i}, {j}) coeffs contain non-finite values.")
            if "lambda_max" in entry and entry["lambda_max"] is not None:
                lmax = float(entry["lambda_max"])
            else:
                poly = np.polynomial.Polynomial(coeff_arr)
                crit = [0.0, float(horizon_seconds)]
                crit.extend(
                    float(r.real)
                    for r in poly.deriv().roots()
                    if abs(r.imag) < 1e-7 and 0.0 < float(r.real) < float(horizon_seconds)
                )
                lmax = max(0.0, float(np.max(poly(crit))))
            if not math.isfinite(lmax) or lmax < 0.0:
                raise ValueError(f"OD ({i}, {j}) has invalid lambda_max={lmax}.")
            params[(i, j)] = (coeff_arr, lmax)
    elif mode == "constant_matrix":
        matrix = np.asarray(raw_demand.get("arrival_rates_per_second"), dtype=float)
        if matrix.shape != (n_nodes, n_nodes) or not np.all(np.isfinite(matrix)) or (matrix < 0.0).any():
            raise ValueError(
                f"demand.arrival_rates_per_second must be a finite nonnegative ({n_nodes}, {n_nodes}) matrix."
            )
        for (i, j), rate in np.ndenumerate(matrix):
            val = float(rate)
            params[(int(i), int(j))] = (np.array([val, 0.0, 0.0, 0.0], dtype=float), val)
    else:
        raise ValueError(f"Unsupported demand.mode={mode!r}; use 'nhpp_polynomial' or 'constant_matrix'.")

    for i in range(n_nodes):
        for j in range(n_nodes):
            params.setdefault((i, j), (np.zeros(4, dtype=float), 0.0))
    return params


def load_instance_config(path: str | Path) -> InstanceConfig:
    """Load and validate an InstanceConfig from a JSON file."""
    cfg_path = Path(path).resolve()
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    travel = np.asarray(raw["travel_time_minutes"], dtype=float)
    if travel.ndim != 2 or travel.shape[0] != travel.shape[1] or not np.all(np.isfinite(travel)) or (travel <= 0).any():
        raise ValueError("travel_time_minutes must be a finite strictly positive square matrix.")

    n_nodes = int(raw.get("n_nodes", travel.shape[0]))
    if n_nodes != travel.shape[0]:
        raise ValueError(f"n_nodes ({n_nodes}) does not match travel_time_minutes shape {travel.shape}.")

    zone_ids = list(raw.get("zone_ids", list(range(n_nodes))))
    if len(zone_ids) != n_nodes:
        raise ValueError("zone_ids length must match n_nodes.")

    horizon_seconds = float(raw.get("horizon_seconds", 7200.0))
    if not math.isfinite(horizon_seconds) or horizon_seconds <= 0.0:
        raise ValueError("horizon_seconds must be a finite positive number.")

    window_start_minutes = float(raw.get("window_start_minutes", 1020.0))

    fleet = raw["fleet"]
    express_num = int(fleet["express_num"])
    premium_num = int(fleet["premium_num"])
    if express_num < 0 or premium_num < 0 or (express_num + premium_num) <= 0:
        raise ValueError("fleet.express_num and fleet.premium_num must be nonnegative with positive sum.")

    nhpp_parameters = _parse_demand(raw["demand"], n_nodes, horizon_seconds)

    raw_pricing = raw.get("pricing", {})
    pricing = PricingConfig(
        express_base_fare=float(raw_pricing.get("express_base_fare", 10.0)),
        premium_base_fare=float(raw_pricing.get("premium_base_fare", 15.0)),
        express_rate_per_km=float(raw_pricing.get("express_rate_per_km", 2.4)),
        premium_rate_per_km=float(raw_pricing.get("premium_rate_per_km", 3.6)),
        average_speed_kmh=float(raw_pricing.get("average_speed_kmh", 25.0)),
        relocation_cost_factor=float(raw_pricing.get("relocation_cost_factor", 0.2)),
    )

    raw_choice = raw.get("passenger_choice", {})
    raw_probs = raw_choice.get("type_probabilities")
    passenger_choice = PassengerChoiceConfig(
        behavioral_epsilon=float(raw_choice.get("behavioral_epsilon", 4.0)),
        log_theta_mean=float(raw_choice.get("log_theta_mean", -1.7)),
        log_theta_sd=float(raw_choice.get("log_theta_sd", 0.6)),
        quality_express=float(raw_choice.get("quality_express", 60.0)),
        quality_premium=float(raw_choice.get("quality_premium", 100.0)),
        type_probabilities=[float(v) for v in raw_probs] if raw_probs is not None else None,
    )

    raw_train = raw.get("training", {})
    training = TrainingConfig(
        num_episodes=int(raw_train.get("num_episodes", 100)),
        learning_rate=float(raw_train.get("learning_rate", 3e-4)),
        beta_per_second=float(raw_train.get("beta_per_second", DEFAULT_BETA_PER_SECOND)),
        smooth_l1_beta=float(raw_train.get("smooth_l1_beta", 500.0)),
        grad_clip_norm=float(raw_train.get("grad_clip_norm", 1.0)),
        hidden_dims=tuple(int(v) for v in raw_train.get("hidden_dims", [256, 256, 256, 128])),
        epsilon_start=float(raw_train.get("epsilon_start", 1.0)),
        epsilon_end=float(raw_train.get("epsilon_end", 0.01)),
        epsilon_decay=float(raw_train.get("epsilon_decay", 0.999970127261722)),
        buffer_capacity=int(raw_train.get("buffer_capacity", 50000)),
        batch_size=int(raw_train.get("batch_size", 64)),
        target_update_freq=int(raw_train.get("target_update_freq", 100)),
        tau=float(raw_train.get("tau", 0.005)),
        save_freq=int(raw_train.get("save_freq", 50)),
        log_freq=int(raw_train.get("log_freq", 1)),
        shared_vehicle_encoding=bool(raw_train.get("shared_vehicle_encoding", True)),
        gpu_replay=bool(raw_train.get("gpu_replay", True)),
        cuda_graphs=bool(raw_train.get("cuda_graphs", True)),
    )
    if training.batch_size < 1:
        raise ValueError(f"training.batch_size must be >= 1, got {training.batch_size}.")
    if training.buffer_capacity < training.batch_size:
        raise ValueError(
            f"training.buffer_capacity ({training.buffer_capacity}) must be >= training.batch_size ({training.batch_size})."
        )

    return InstanceConfig(
        n_nodes=n_nodes,
        zone_ids=zone_ids,
        horizon_seconds=horizon_seconds,
        window_start_minutes=window_start_minutes,
        express_num=express_num,
        premium_num=premium_num,
        travel_matrix=travel,
        nhpp_parameters=nhpp_parameters,
        pricing=pricing,
        passenger_choice=passenger_choice,
        training=training,
        description=str(raw.get("description", "")),
        source_path=str(cfg_path),
    )
