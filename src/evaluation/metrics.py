"""
metrics.py — Evaluation metrics for neural decoding quality.

Standard metrics:
- R² (coefficient of determination)
- Mean squared error
- Correlation coefficient
- Bit rate (information-theoretic metric for BCI performance)
- Throughput (effective bit rate accounting for latency)
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class DecodingMetrics:
    """Results from decoder evaluation."""
    r2_per_dim: np.ndarray           # R² for each output dimension
    r2_mean: float                   # Mean R² across dimensions
    rmse_per_dim: np.ndarray         # RMSE for each dimension
    rmse_mean: float                 # Mean RMSE
    correlation_per_dim: np.ndarray  # Pearson r per dimension
    correlation_mean: float          # Mean correlation
    bit_rate: Optional[float] = None # Bits per second (for discrete targets)
    throughput: Optional[float] = None  # Effective bit rate with latency
    latency_ms: Optional[float] = None  # Decoding latency


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute R² (coefficient of determination).

    R² = 1 - (SS_res / SS_tot)
    where SS_res = sum((y_true - y_pred)²)
          SS_tot = sum((y_true - mean(y_true))²)

    Range: -∞ to 1
    - 1.0 = perfect prediction
    - 0.0 = predicting mean
    - < 0 = worse than predicting mean
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return 0.0

    return float(1 - ss_res / ss_tot)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute root mean squared error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Pearson correlation coefficient."""
    if len(y_true) < 2:
        return 0.0

    corr = np.corrcoef(y_true, y_pred)[0, 1]
    return float(np.nan_to_num(corr, nan=0.0))


def evaluate_decoder(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    baseline_pred: Optional[np.ndarray] = None,
) -> DecodingMetrics:
    """
    Evaluate decoder performance on multi-dimensional targets.

    Args:
        y_true: Ground truth, shape [n_samples, n_dims]
        y_pred: Predictions, shape [n_samples, n_dims]
        baseline_pred: Baseline predictions (e.g., mean predictor)
                      If provided, compute metrics relative to baseline

    Returns:
        DecodingMetrics with per-dimension and aggregate statistics
    """
    if y_true.ndim == 1:
        y_true = y_true[:, np.newaxis]
    if y_pred.ndim == 1:
        y_pred = y_pred[:, np.newaxis]

    n_dims = y_true.shape[1]
    r2_per_dim = np.zeros(n_dims)
    rmse_per_dim = np.zeros(n_dims)
    corr_per_dim = np.zeros(n_dims)

    for dim in range(n_dims):
        r2_per_dim[dim] = compute_r2(y_true[:, dim], y_pred[:, dim])
        rmse_per_dim[dim] = compute_rmse(y_true[:, dim], y_pred[:, dim])
        corr_per_dim[dim] = compute_correlation(y_true[:, dim], y_pred[:, dim])

    return DecodingMetrics(
        r2_per_dim=r2_per_dim,
        r2_mean=float(np.mean(r2_per_dim)),
        rmse_per_dim=rmse_per_dim,
        rmse_mean=float(np.mean(rmse_per_dim)),
        correlation_per_dim=corr_per_dim,
        correlation_mean=float(np.mean(corr_per_dim)),
    )


def compute_bit_rate(
    n_targets: int,
    accuracy: float,
    bin_duration: float = 0.1,  # seconds
) -> float:
    """
    Compute bit rate for discrete target selection task.

    Bit rate = log₂(n_targets) * accuracy / bin_duration

    This is the standard metric for BCIs in clinical settings.

    Args:
        n_targets: Number of selectable targets
        accuracy: Classification accuracy (0-1)
        bin_duration: Time per selection attempt (seconds)

    Returns:
        Bit rate in bits per second
    """
    if accuracy <= 0:
        return 0.0

    information_per_trial = np.log2(n_targets)
    return information_per_trial * accuracy / bin_duration


def compute_throughput(
    bit_rate: float,
    latency_ms: float,
) -> float:
    """
    Compute effective throughput accounting for latency.

    Throughput = bit_rate * (1 - latency_factor)

    Where latency_factor reflects how much latency reduces performance
    in closed-loop applications.
    """
    latency_s = latency_ms / 1000
    latency_penalty = min(latency_s * 0.5, 0.5)  # Heuristic penalty
    return bit_rate * (1 - latency_penalty)


def compare_decoders(
    metrics_list: list[DecodingMetrics],
    names: list[str],
) -> dict:
    """
    Compare multiple decoders' performance.

    Returns:
        Dict with performance comparison summary
    """
    comparison = {
        "names": names,
        "mean_r2": [m.r2_mean for m in metrics_list],
        "mean_rmse": [m.rmse_mean for m in metrics_list],
        "mean_correlation": [m.correlation_mean for m in metrics_list],
    }

    # Rank decoders
    ranked = sorted(
        zip(names, [m.r2_mean for m in metrics_list]),
        key=lambda x: x[1],
        reverse=True,
    )

    comparison["ranking"] = ranked

    return comparison
