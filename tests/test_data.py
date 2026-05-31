"""Tests for synthetic data generation and evaluation metrics."""

import numpy as np
import pytest
from src.data.synthetic import generate_reaching_task_data, generate_random_walk_data, SyntheticDataset
from src.evaluation.metrics import (
    compute_r2,
    compute_rmse,
    compute_correlation,
    evaluate_decoder,
)


class TestSyntheticData:
    def test_reaching_task_shapes(self):
        d = generate_reaching_task_data(n_neurons=10, n_reaches=8, random_seed=0)
        assert d.spikes.ndim == 2
        assert d.kinematics.ndim == 2
        assert d.spikes.shape[1] == 10
        assert d.kinematics.shape[1] == 4  # [pos_x, pos_y, vel_x, vel_y]
        assert d.spikes.shape[0] == d.kinematics.shape[0]

    def test_reaching_task_nonnegative_spikes(self):
        d = generate_reaching_task_data(n_neurons=5, n_reaches=5, random_seed=1)
        assert np.all(d.spikes >= 0)

    def test_reaching_task_reproducibility(self):
        d1 = generate_reaching_task_data(n_neurons=5, n_reaches=5, random_seed=42)
        d2 = generate_reaching_task_data(n_neurons=5, n_reaches=5, random_seed=42)
        np.testing.assert_array_equal(d1.spikes, d2.spikes)

    def test_reaching_task_different_seeds(self):
        d1 = generate_reaching_task_data(n_neurons=5, n_reaches=5, random_seed=0)
        d2 = generate_reaching_task_data(n_neurons=5, n_reaches=5, random_seed=1)
        assert not np.array_equal(d1.spikes, d2.spikes)

    def test_random_walk_shapes(self):
        d = generate_random_walk_data(n_neurons=8, n_samples=200, random_seed=0)
        assert d.spikes.shape == (200, 8)
        assert d.kinematics.shape == (200, 4)

    def test_timestamps_monotonic(self):
        d = generate_reaching_task_data(n_neurons=5, n_reaches=5, random_seed=0)
        assert np.all(np.diff(d.timestamps) > 0)

    def test_noise_fraction_zero(self):
        """With noise_fraction=0, all neurons should be tuned."""
        d = generate_reaching_task_data(
            n_neurons=10, n_reaches=20, noise_fraction=0.0, random_seed=0
        )
        assert d.spikes.shape[1] == 10


class TestEvaluationMetrics:
    def test_r2_perfect(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        assert compute_r2(y, y) == pytest.approx(1.0)

    def test_r2_mean_predictor(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.full_like(y, y.mean())
        assert compute_r2(y, y_pred) == pytest.approx(0.0)

    def test_r2_constant_target(self):
        y = np.ones(10) * 5
        y_pred = np.zeros(10)
        assert compute_r2(y, y_pred) == 0.0

    def test_rmse_zero(self):
        y = np.arange(5.0)
        assert compute_rmse(y, y) == pytest.approx(0.0)

    def test_rmse_positive(self):
        y = np.zeros(4)
        y_pred = np.ones(4)
        assert compute_rmse(y, y_pred) == pytest.approx(1.0)

    def test_correlation_perfect(self):
        y = np.arange(10.0)
        assert compute_correlation(y, y) == pytest.approx(1.0)

    def test_correlation_anti(self):
        y = np.arange(10.0)
        assert compute_correlation(y, -y) == pytest.approx(-1.0)

    def test_correlation_short_signal(self):
        assert compute_correlation(np.array([1.0]), np.array([1.0])) == 0.0

    def test_evaluate_decoder_multidim(self):
        n = 50
        y_true = np.random.randn(n, 4)
        y_pred = y_true + np.random.randn(n, 4) * 0.1  # Small noise
        metrics = evaluate_decoder(y_true, y_pred)
        assert metrics.r2_per_dim.shape == (4,)
        assert metrics.r2_mean > 0.5  # High R² since pred ≈ true

    def test_evaluate_decoder_1d(self):
        y_true = np.arange(20.0)
        y_pred = y_true + np.random.randn(20) * 0.5
        metrics = evaluate_decoder(y_true, y_pred)
        assert metrics.r2_mean > 0.5
