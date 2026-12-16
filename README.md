# Joint Dispatching and Relocation with Approximate Dynamic Programming

Core implementation for:

**Approximate Dynamic Programming for Joint Dispatching and Relocation in Heterogeneous Autonomous Ride-Hailing Systems**

This repository provides clean, self-contained implementations of the three core methods studied in the paper (`ADP-NHPP`, `ADP-HPP`, and `FA-HPP`), driven by a unified JSON data/configuration interface so that researchers can directly plug in their own network and demand datasets. Note that this release contains the core method implementations and example configurations only (not the full out-of-sample November evaluation or sensitivity-sweep scripts used to generate Tables 6--7):

- **`ADP-NHPP`** (`methods/adp_nhpp.py`): Proposed unified post-decision-state Approximate Dynamic Programming under a Non-Homogeneous Poisson Process (NHPP) demand model, continuous-time exponential discounting, bounded-rationality passenger choice, in-transit remaining travel-time encoding, Smooth L1 loss, and Adam with gradient-norm clipping.
- **`ADP-HPP`** (`methods/adp_hpp.py`): Homogeneous Poisson Process (HPP) ADP benchmark sharing the exact same SMDP environment, value network, and training procedure with matched constant arrival rates.
- **`FA-HPP`** (`methods/fa_hpp.py`): Fluid Approximation HPP benchmark solved via SciPy's HiGHS linear programming solver (no commercial solver license required), outputting stationary dispatching probabilities ($\delta_{ij}$) and relocation matrices ($\phi^E, \phi^P$).

---

## Installation

Python 3.10+ with `numpy`, `scipy`, and `torch` (CPU or CUDA):

```bash
pip install -r requirements.txt
```

Or using `uv`:

```bash
uv sync
```

---

## Repository Structure

```text
.
├── configs/
│   ├── sample_instance.json          # Sample 9-zone NHPP instance (Manhattan evening peak)
│   └── custom_example_3zones.json    # Minimal 3-zone custom dataset template (constant rates)
├── methods/
│   ├── config_loader.py              # Unified JSON dataset & hyperparameter loader
│   ├── adp_nhpp.py                   # Proposed ADP-NHPP method (Algorithm 1)
│   ├── _cuda_runtime.py              # Shared-encoding CUDA runtime for ADP
│   ├── adp_hpp.py                    # ADP-HPP benchmark
│   └── fa_hpp.py                     # FA-HPP fluid approximation LP benchmark
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

Run any of the three methods from the repository root using `--config`:

### 1. Proposed Method: ADP-NHPP

```bash
python -m methods.adp_nhpp --config configs/sample_instance.json --output-dir outputs/adp_nhpp
```

### 2. Benchmark 1: ADP-HPP

```bash
python -m methods.adp_hpp --config configs/sample_instance.json --output-dir outputs/adp_hpp
```

### 3. Benchmark 2: FA-HPP

```bash
python -m methods.fa_hpp --config configs/sample_instance.json --output-dir outputs/fa_hpp
```

Quick smoke test on a custom small instance or shortened horizon:

```bash
python -m methods.adp_nhpp --config configs/custom_example_3zones.json --episodes 2 --device cpu
python -m methods.adp_hpp --config configs/custom_example_3zones.json --episodes 2 --device cpu
python -m methods.fa_hpp --config configs/custom_example_3zones.json
```

Common CLI options for `adp_nhpp` and `adp_hpp`:
- `--config <path>`: Path to your instance JSON file.
- `--output-dir <dir>`: Output directory for `episode_metrics.csv`, `run_metadata.json`, and trained `.pth` checkpoints.
- `--episodes <int>`: Override `training.num_episodes`.
- `--horizon <float>`: Override `horizon_seconds`.
- `--device auto|cpu|cuda`: Select compute device (defaults to `auto`).
- `--seed <int>`: Random seed (default `42`).
- `--no-save`: Skip writing `.pth` checkpoint files.

---

## Using Your Own Dataset (JSON Interface)

Replace `configs/sample_instance.json` with your own JSON file following the schema in `configs/custom_example_3zones.json`:

| Field | Description |
| :--- | :--- |
| `n_nodes` | Number of spatial zones $|\mathcal{I}|$. |
| `zone_ids` | Optional list of zone identifiers (length `n_nodes`). |
| `horizon_seconds` | Operational horizon $T$ in seconds (e.g., `7200.0` for 2 hours). |
| `fleet` | `express_num` and `premium_num` vehicle counts. |
| `travel_time_minutes` | $n \times n$ matrix of mean OD travel times in minutes (strictly positive). |
| `demand` | Supports two modes:<br>• `"mode": "nhpp_polynomial"` with `polynomial_od_entries` (`origin`, `destination`, `coeffs` $[a_0, a_1, a_2, a_3]$ for $\lambda_{ij}(t)=\sum_{k=0}^{3} a_k t^k$, optional `lambda_max`);<br>• `"mode": "constant_matrix"` with an $n \times n$ matrix `arrival_rates_per_second`. |
| `pricing` | Base fares, per-km rates, average speed (km/h), and `relocation_cost_factor`. |
| `passenger_choice` | Bounded-rationality utility parameters (`behavioral_epsilon`, `log_theta_mean`, `log_theta_sd`, `quality_express`, `quality_premium`). |
| `training` | Learning rate $\eta$, continuous-time discount rate $\beta$ (`beta_per_second`), Smooth L1 threshold $\xi$ (`smooth_l1_beta`), gradient-norm clip (`grad_clip_norm`), network `hidden_dims`, exploration schedule, replay buffer size, mini-batch size, and target soft-update parameters. |

---

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file.
