"""Tests for Kalman filter decoder."""

import numpy as np
import pytest
from src.data.synthetic import generate_reaching_task_data
from src.decoding.kalman import KalmanDecoder, KalmanState, KalmanParams


def make_dataset(n_neurons=20, n_reaches=30, seed=0):
    d = generate_reaching_task_data(
        n_neurons=n_neurons, n_reaches=n_reaches, random_seed=seed
    )
    n = d.n_samples
    # Append offset column → 5-dim state
    kin5 = np.hstack([d.kinematics, np.ones((n, 1))])
    split = int(0.8 * n)
    return (
        d.spikes[:split], kin5[:split],
        d.spikes[split:], kin5[split:],
    )


class TestKalmanDecoder:
    def test_fit_returns_self(self):
        tr_spikes, tr_kin, _, _ = make_dataset()
        decoder = KalmanDecoder(n_state=5, n_neurons=20)
        result = decoder.fit(tr_spikes, tr_kin)
        assert result is decoder

    def test_fit_sets_params(self):
        tr_spikes, tr_kin, _, _ = make_dataset()
        decoder = KalmanDecoder(n_state=5, n_neurons=20)
        decoder.fit(tr_spikes, tr_kin)
        assert decoder.params is not None
        assert isinstance(decoder.params, KalmanParams)
        assert decoder.params.A.shape == (5, 5)
        assert decoder.params.H.shape == (20, 5)

    def test_predict_returns_state(self):
        tr_spikes, tr_kin, te_spikes, _ = make_dataset()
        decoder = KalmanDecoder(n_state=5, n_neurons=20)
        decoder.fit(tr_spikes, tr_kin)
        state = decoder.predict(te_spikes[0])
        assert isinstance(state, KalmanState)
        assert state.x.shape == (5, 1)
        assert state.P.shape == (5, 5)

    def test_predict_without_fit_raises(self):
        decoder = KalmanDecoder(n_state=5, n_neurons=20)
        with pytest.raises(AssertionError):
            decoder.predict(np.zeros(20))

    def test_decode_offline_shape(self):
        tr_spikes, tr_kin, te_spikes, _ = make_dataset()
        decoder = KalmanDecoder(n_state=5, n_neurons=20)
        decoder.fit(tr_spikes, tr_kin)
        decoded = decoder.decode_offline(te_spikes)
        assert decoded.shape == (len(te_spikes), 5)

    def test_r2_above_chance(self):
        """Kalman decoder should explain >0% variance on velocity."""
        from src.evaluation.metrics import evaluate_decoder
        tr_spikes, tr_kin, te_spikes, te_kin = make_dataset(
            n_neurons=40, n_reaches=60, seed=1
        )
        decoder = KalmanDecoder(n_state=5, n_neurons=40)
        decoder.fit(tr_spikes, tr_kin)
        decoded = decoder.decode_offline(te_spikes)
        metrics = evaluate_decoder(te_kin[:, 2:4], decoded[:, 2:4])
        assert metrics.r2_mean > 0.0

    def test_reset_clears_state(self):
        tr_spikes, tr_kin, te_spikes, _ = make_dataset()
        decoder = KalmanDecoder(n_state=5, n_neurons=20)
        decoder.fit(tr_spikes, tr_kin)
        decoder.predict(te_spikes[0])
        decoder.reset()
        assert np.all(decoder.state.x == 0)

    def test_dimension_mismatch_raises(self):
        tr_spikes, tr_kin, _, _ = make_dataset()
        decoder = KalmanDecoder(n_state=5, n_neurons=20)
        bad_kin = tr_kin[:-5]  # Different length
        with pytest.raises(AssertionError):
            decoder.fit(tr_spikes, bad_kin)
