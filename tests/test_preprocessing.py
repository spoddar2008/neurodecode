"""Tests for preprocessing filters."""

import numpy as np
import pytest
from src.preprocessing.filters import (
    BandpassFilter,
    NotchFilter,
    CommonAverageReference,
    SignalPreprocessor,
)

SAMPLE_RATE = 30000  # Hz


def make_signal(duration=0.1, sr=SAMPLE_RATE):
    t = np.arange(0, duration, 1 / sr)
    return np.random.RandomState(0).randn(len(t)) * 50  # µV


class TestBandpassFilter:
    def test_output_shape(self):
        sig = make_signal()
        bp = BandpassFilter(300, 6000, SAMPLE_RATE)
        out = bp.apply(sig)
        assert out.shape == sig.shape

    def test_attenuates_low_freq(self):
        """DC component should be attenuated by a spike-band filter."""
        t = np.arange(0, 1.0, 1 / SAMPLE_RATE)
        dc = np.ones(len(t)) * 100.0
        bp = BandpassFilter(300, 6000, SAMPLE_RATE)
        out = bp.apply(dc)
        assert np.abs(out).mean() < 1.0  # Nearly zeroed

    def test_invalid_range_raises(self):
        with pytest.raises(ValueError):
            BandpassFilter(6000, 300, SAMPLE_RATE)

    def test_multichannel(self):
        sig = np.random.randn(16, 3000)
        bp = BandpassFilter(300, 6000, SAMPLE_RATE)
        out = bp.apply(sig, axis=1)
        assert out.shape == sig.shape


class TestNotchFilter:
    def test_output_shape(self):
        sig = make_signal()
        nf = NotchFilter(60, SAMPLE_RATE)
        out = nf.apply(sig)
        assert out.shape == sig.shape

    def test_attenuates_line_freq(self):
        """60 Hz sine should be significantly attenuated by the notch filter."""
        t = np.arange(0, 1.0, 1 / SAMPLE_RATE)
        tone = np.sin(2 * np.pi * 60 * t) * 100
        nf = NotchFilter(60, SAMPLE_RATE, quality=30.0)
        out = nf.apply(tone)
        # Causal (single-pass) notch achieves >50% power reduction
        assert np.std(out) < np.std(tone) * 0.5


class TestCommonAverageReference:
    def test_zero_mean_after_car(self):
        rng = np.random.RandomState(1)
        sig = rng.randn(8, 1000) + rng.randn(1, 1000) * 10  # common noise
        car = CommonAverageReference(method="mean")
        out = car.apply(sig)
        assert out.shape == sig.shape
        np.testing.assert_allclose(out.mean(axis=0), 0.0, atol=1e-10)

    def test_median_car(self):
        sig = np.random.randn(8, 500)
        car = CommonAverageReference(method="median")
        out = car.apply(sig)
        assert out.shape == sig.shape

    def test_invalid_method_raises(self):
        car = CommonAverageReference(method="bad")
        with pytest.raises(ValueError):
            car.apply(np.random.randn(4, 100))

    def test_invalid_ndim_raises(self):
        car = CommonAverageReference()
        with pytest.raises(ValueError):
            car.apply(np.random.randn(100))


class TestSignalPreprocessor:
    def test_full_pipeline(self):
        sig = np.random.RandomState(0).randn(16, 3000) * 50
        proc = SignalPreprocessor(SAMPLE_RATE)
        out = proc.process(sig)
        assert out.shape == sig.shape

    def test_no_filters(self):
        sig = np.random.randn(4, 500).astype(np.float32) * 10
        proc = SignalPreprocessor(SAMPLE_RATE, apply_notch=False, apply_car=False)
        out = proc.process(sig)
        assert out.shape == sig.shape
