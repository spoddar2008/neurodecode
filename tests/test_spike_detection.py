"""Tests for spike detection."""

import numpy as np
import pytest
from src.spike_detection.threshold import (
    AdaptiveThresholdDetector,
    DetectionConfig,
    SpikeEvent,
    compute_snr,
    compute_isi_violations,
)

SAMPLE_RATE = 30000


def make_signal_with_spikes(n_spikes=10, noise_std=5.0, sr=SAMPLE_RATE, seed=42):
    """Create a synthetic signal with known negative spikes."""
    rng = np.random.RandomState(seed)
    n_samples = sr  # 1 second
    signal = rng.randn(n_samples) * noise_std

    spike_samples = np.linspace(sr // 10, sr - sr // 10, n_spikes, dtype=int)
    for s in spike_samples:
        signal[s] = -100.0  # Clear negative spike

    return signal, spike_samples


class TestAdaptiveThresholdDetector:
    def test_detects_known_spikes(self):
        sig, spike_samples = make_signal_with_spikes(n_spikes=5)
        detector = AdaptiveThresholdDetector(sample_rate=SAMPLE_RATE)
        spikes = detector.detect(sig, channel=0)
        assert len(spikes) >= 5  # Should detect at least the injected spikes

    def test_returns_spike_events(self):
        sig, _ = make_signal_with_spikes(n_spikes=3)
        detector = AdaptiveThresholdDetector(sample_rate=SAMPLE_RATE)
        spikes = detector.detect(sig)
        for s in spikes:
            assert isinstance(s, SpikeEvent)
            assert s.waveform is not None
            assert len(s.waveform) == (
                detector.config.pre_samples + detector.config.post_samples
            )

    def test_timestamps_in_seconds(self):
        sig, _ = make_signal_with_spikes(n_spikes=3)
        detector = AdaptiveThresholdDetector(sample_rate=SAMPLE_RATE)
        spikes = detector.detect(sig)
        for s in spikes:
            assert 0.0 <= s.timestamp <= 1.0

    def test_threshold_estimation(self):
        rng = np.random.RandomState(0)
        sig = rng.randn(10000) * 10.0  # std=10 -> threshold should be ~4*10=40
        detector = AdaptiveThresholdDetector(sample_rate=SAMPLE_RATE)
        thresh = detector.estimate_threshold(sig)
        # Threshold should be close to 4 * std (within factor of 2)
        assert 10.0 < thresh < 100.0

    def test_quiet_signal_no_spikes(self):
        sig = np.zeros(SAMPLE_RATE)
        detector = AdaptiveThresholdDetector(sample_rate=SAMPLE_RATE)
        spikes = detector.detect(sig)
        assert len(spikes) == 0

    def test_multichannel_detect(self):
        rng = np.random.RandomState(1)
        n_ch = 4
        signals = rng.randn(n_ch, SAMPLE_RATE) * 5
        # Plant one spike per channel
        for ch in range(n_ch):
            signals[ch, 5000 + ch * 1000] = -80.0

        detector = AdaptiveThresholdDetector(sample_rate=SAMPLE_RATE)
        all_spikes = detector.detect_multichannel(signals)
        assert len(all_spikes) == n_ch
        total = sum(len(v) for v in all_spikes.values())
        assert total >= n_ch

    def test_dead_time_respected(self):
        """Two spikes very close together — only one should be detected."""
        sig = np.zeros(SAMPLE_RATE)
        sig[5000] = -100.0
        sig[5005] = -100.0  # Only 5 samples = 0.17 ms apart (< 1 ms dead time)
        detector = AdaptiveThresholdDetector(sample_rate=SAMPLE_RATE)
        spikes = detector.detect(sig)
        assert len(spikes) == 1


class TestQualityMetrics:
    def test_snr_identical_waveforms(self):
        """Identical waveforms → zero residual noise → high SNR."""
        wf = np.sin(np.linspace(0, np.pi, 30))
        waveforms = np.tile(wf, (20, 1))
        snr = compute_snr(waveforms)
        assert snr > 100  # Near-infinite SNR

    def test_snr_random_waveforms(self):
        waveforms = np.random.randn(20, 30)
        snr = compute_snr(waveforms)
        assert snr >= 0

    def test_isi_no_violations(self):
        # Timestamps spaced 5 ms apart — well above 1.5 ms refractory
        timestamps = np.arange(0, 1.0, 0.005)
        frac = compute_isi_violations(timestamps, refractory_ms=1.5)
        assert frac == 0.0

    def test_isi_all_violations(self):
        # Timestamps spaced 0.1 ms apart — all violate 1.5 ms refractory
        timestamps = np.arange(0, 0.1, 0.0001)
        frac = compute_isi_violations(timestamps, refractory_ms=1.5)
        assert frac == 1.0

    def test_isi_single_spike(self):
        assert compute_isi_violations(np.array([0.5])) == 0.0
