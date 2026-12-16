"""ADP under Homogeneous Poisson Process (ADP-HPP) benchmark.

Reuses the exact post-decision-state SMDP environment, neural value network,
continuous-time discounting, Smooth L1 loss, and bounded-rationality passenger
choice model from `methods.adp_nhpp`, replacing only the arrival process with
matched constant-rate HPP arrivals.
"""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import time
from typing import Optional

import numpy as np

try:
    from methods import adp_nhpp as core
    from methods.config_loader import (
        InstanceConfig,
        compute_matched_hpp_rates,
        load_instance_config,
    )
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from methods import adp_nhpp as core
    from methods.config_loader import (
        InstanceConfig,
        compute_matched_hpp_rates,
        load_instance_config,
    )


def _constant_parameters(rates: np.ndarray):
    rates = np.asarray(rates, dtype=float)
    if rates.ndim != 2 or rates.shape[0] != rates.shape[1] or not np.isfinite(rates).all() or (rates < 0.0).any():
        raise ValueError("HPP rates must be a finite nonnegative square matrix.")
    return {
        (int(i), int(j)): (np.array([float(val), 0.0, 0.0, 0.0], dtype=float), float(val))
        for (i, j), val in np.ndenumerate(rates)
    }


class HomogeneousUtilityPassengerGenerator(core.EfficientNHPPPassengerGenerator):
    """Constant-rate HPP arrival generator with bounded-rationality class choice."""

    def __init__(
        self,
        rates: np.ndarray,
        horizon_seconds: float,
        travel_matrix: np.ndarray,
        revenue_calculator: core.RevenueCalculator,
        *,
        seed: int = 42,
        behavioral_epsilon: float = core.DEFAULT_BEHAVIORAL_EPSILON,
        passenger_choice_config=None,
    ):
        self.rates = np.asarray(rates, dtype=float).copy()
        super().__init__(
            n_nodes=len(self.rates),
            passenger_generation_logic_time=horizon_seconds,
            nhpp_parameters=_constant_parameters(self.rates),
            use_nhpp_package=False,
            legacy_passenger_generation=False,
            travel_matrix=travel_matrix,
            revenue_calculator=revenue_calculator,
            behavioral_epsilon=behavioral_epsilon,
            passenger_choice_config=passenger_choice_config,
        )
        self.rng = np.random.default_rng(seed)
        self.passenger_generation_mode = "hpp"

    def generate_nhpp_passengers_fast(self) -> int:
        tick = time.perf_counter()
        self.passenger_queue = deque()
        self.next_id = 0
        self._reset_statistics()
        self._compute_expected_passengers()
        horizon = self.passenger_generation_logic_time
        arrivals = []
        for (origin, destination), rate in np.ndenumerate(self.rates):
            count = int(self.rng.poisson(float(rate) * horizon))
            times = np.minimum(self.rng.random(count) * horizon, np.nextafter(horizon, 0.0))
            arrivals.extend((float(t), int(origin), int(destination)) for t in times)
            self.generation_stats["od_generation_counts"][(int(origin), int(destination))] = count
        arrivals.sort(key=lambda row: (row[0], row[1], row[2]))
        labels = self.utility_choice.sample_types([r[1] for r in arrivals], [r[2] for r in arrivals])
        kinds = (core.PassengerType.EXPRESS, core.PassengerType.DUAL, core.PassengerType.PREMIUM)
        for index, ((arrival, origin, destination), label) in enumerate(zip(arrivals, labels)):
            passenger = core.Passenger(index, arrival, origin, destination, kinds[int(label)])
            self.passenger_queue.append(passenger)
            self._update_statistics(passenger)
        self.next_id = len(arrivals)
        self.generation_stats.update(
            actual_total_passengers=len(arrivals),
            generation_time=time.perf_counter() - tick,
            demand_model="HPP",
        )
        return len(arrivals)


class HomogeneousRideHailingEnv(core.EfficientNHPPRideHailingEnv):
    """SMDP environment driven by matched constant-rate HPP arrivals."""

    def __init__(self, config: InstanceConfig, *, seed: int = 42):
        self.hpp_rates = compute_matched_hpp_rates(
            config.nhpp_parameters, config.n_nodes, config.horizon_seconds
        )
        super().__init__(
            n_nodes=config.n_nodes,
            express_num=config.express_num,
            premium_num=config.premium_num,
            travel_matrix=config.travel_matrix,
            nhpp_parameters=_constant_parameters(self.hpp_rates),
            passenger_generation_time=config.horizon_seconds,
            use_nhpp_package=False,
            window_start_minutes=config.window_start_minutes,
            legacy_passenger_generation=False,
            beta_per_second=config.training.beta_per_second,
            behavioral_epsilon=config.passenger_choice.behavioral_epsilon,
            pricing_config=config.pricing,
            passenger_choice_config=config.passenger_choice,
        )
        self.passenger_generator = HomogeneousUtilityPassengerGenerator(
            self.hpp_rates,
            config.horizon_seconds,
            config.travel_matrix,
            self.network.revenue_calculator,
            seed=seed,
            behavioral_epsilon=config.passenger_choice.behavioral_epsilon,
            passenger_choice_config=config.passenger_choice,
        )
        self.passenger_generation_mode = "hpp"


def train_adp_hpp(
    config: InstanceConfig,
    *,
    output_dir: str | Path = "outputs/adp_hpp",
    episodes: Optional[int] = None,
    horizon_seconds: Optional[float] = None,
    device: str = "auto",
    seed: int = 42,
    save_model: bool = True,
):
    """Train ADP-HPP from an InstanceConfig."""
    if episodes is not None:
        config.training.num_episodes = int(episodes)
    if horizon_seconds is not None:
        config.horizon_seconds = float(horizon_seconds)

    core.set_random_seed(seed)
    env = HomogeneousRideHailingEnv(config, seed=seed)
    return core.train_agent_in_env(
        config=config,
        env=env,
        method_name="adp_hpp",
        output_dir=output_dir,
        device=device,
        save_model=save_model,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ADP-HPP from a JSON instance config.")
    parser.add_argument("--config", type=str, default="configs/sample_instance.json", help="Instance JSON path.")
    parser.add_argument("--output-dir", type=str, default="outputs/adp_hpp", help="Directory for logs and checkpoints.")
    parser.add_argument("--episodes", type=int, default=None, help="Override training.num_episodes.")
    parser.add_argument("--horizon", type=float, default=None, help="Override horizon_seconds.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Compute device.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no-save", action="store_true", help="Disable writing .pth checkpoints.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_instance_config(args.config)
    train_adp_hpp(
        config,
        output_dir=args.output_dir,
        episodes=args.episodes,
        horizon_seconds=args.horizon,
        device=args.device,
        seed=args.seed,
        save_model=not args.no_save,
    )


if __name__ == "__main__":
    main()
