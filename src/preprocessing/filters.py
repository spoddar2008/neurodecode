"""
filters.py — Bandpass and notch filtering for neural signals.

Implements common filtering operations:
- Bandpass filtering for spike band (300-6000 Hz)
- Bandpass filtering for LFP (0.1-300 Hz)
- Notch filtering for 50/60 Hz electrical noise
- Common Average Reference (CAR) to remove common noise

All filters use scipy.signal for efficiency.
"""

import numpy as np
from scipy import signal
from typing import Optional, Tuple


class BandpassFilter:
    """Apply bandpass filtering to neural recordings."""

    def __init__(
        self,
        lowcut: float,
        highcut: float,
        sample_rate: float,
        order: int = 4,
    ):
        """
        Args:
            lowcut: Lower cutoff frequency (Hz)
            highcut: Upper cutoff frequency (Hz)
            sample_rate: Sampling rate (Hz)
            order: Filter order
        """
        self.lowcut = lowcut
        self.highcut = highcut
        self.sample_rate = sample_rate
        self.order = order

        # Design the filter
        nyquist = sample_rate / 2
        low = lowcut / nyquist
        high = highcut / nyquist

        # Ensure valid frequency range
        low = np.clip(low, 0.001, 0.999)
        high = np.clip(high, 0.001, 0.999)

        if low >= high:
            raise ValueError(f"Invalid frequency range: {lowcut}-{highcut} Hz")

        self.sos = signal.butter(
            order, [low, high], btype="band", output="sos"
        )

    def apply(self, signal_data: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Apply bandpass filter to signal.

        Args:
            signal_data: Input signal array
            axis: Axis along which to apply filter (default: 0 for time)

        Returns:
            Filtered signal (same shape as input)
        """
        # Move time axis to position 0 for filtering
        if axis != 0:
            signal_data = np.moveaxis(signal_data, axis, 0)

        filtered = signal.sosfilt(self.sos, signal_data, axis=0)

        # Move axis back
        if axis != 0:
            filtered = np.moveaxis(filtered, 0, axis)

        return filtered


class NotchFilter:
    """Apply notch filter to remove electrical noise (50/60 Hz)."""

    def __init__(
        self,
        freq: float,
        sample_rate: float,
        quality: float = 30.0,
        order: int = 5,
    ):
        """
        Args:
            freq: Frequency to notch (Hz) - typically 50 or 60
            sample_rate: Sampling rate (Hz)
            quality: Q factor (higher = narrower notch)
            order: Filter order
        """
        self.freq = freq
        self.sample_rate = sample_rate

        # Design the filter (iirnotch returns (b, a); convert to SOS for stability)
        b, a = signal.iirnotch(freq, quality, fs=sample_rate)
        self.sos = signal.tf2sos(b, a)

    def apply(self, signal_data: np.ndarray, axis: int = 0) -> np.ndarray:
        """Apply notch filter."""
        if axis != 0:
            signal_data = np.moveaxis(signal_data, axis, 0)

        filtered = signal.sosfilt(self.sos, signal_data, axis=0)

        if axis != 0:
            filtered = np.moveaxis(filtered, 0, axis)

        return filtered


class CommonAverageReference:
    """Remove common noise via common average reference (CAR)."""

    def __init__(self, method: str = "mean"):
        """
        Args:
            method: "mean" (subtract mean) or "median" (subtract median)
        """
        self.method = method

    def apply(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Apply CAR to multi-channel signal.

        Args:
            signal_data: Array of shape [n_channels, n_samples] or
                        [n_samples, n_channels]

        Returns:
            CAR-corrected signal (same shape as input)
        """
        if signal_data.ndim != 2:
            raise ValueError("Signal must be 2D: [channels, samples] or [samples, channels]")

        # Assume first dimension is channels (standard in neuroscience)
        if self.method == "mean":
            common = signal_data.mean(axis=0, keepdims=True)
        elif self.method == "median":
            common = np.median(signal_data, axis=0, keepdims=True)
        else:
            raise ValueError(f"Unknown CAR method: {self.method}")

        return signal_data - common


class SignalPreprocessor:
    """
    Complete preprocessing pipeline for neural signals.

    Steps:
    1. Notch filter (remove 50/60 Hz)
    2. CAR (remove common noise)
    3. Bandpass filter (spike band)
    """

    def __init__(
        self,
        sample_rate: float,
        apply_notch: bool = True,
        apply_car: bool = True,
        spike_band: Tuple[float, float] = (300, 6000),
        line_freq: float = 60.0,
    ):
        """
        Args:
            sample_rate: Sampling rate (Hz)
            apply_notch: Whether to apply notch filter
            apply_car: Whether to apply common average reference
            spike_band: Frequency band for spike detection (Hz)
            line_freq: Line frequency for notch filter (50 or 60 Hz)
        """
        self.sample_rate = sample_rate

        if apply_notch:
            self.notch = NotchFilter(line_freq, sample_rate)
        else:
            self.notch = None

        if apply_car:
            self.car = CommonAverageReference()
        else:
            self.car = None

        self.bandpass = BandpassFilter(
            spike_band[0], spike_band[1], sample_rate
        )

    def process(self, signal_data: np.ndarray) -> np.ndarray:
        """
        Apply full preprocessing pipeline.

        Args:
            signal_data: Multi-channel signal [n_channels, n_samples]

        Returns:
            Preprocessed signal
        """
        result = signal_data.astype(np.float32)

        if self.notch is not None:
            result = self.notch.apply(result)

        if self.car is not None:
            result = self.car.apply(result)

        # Bandpass filter
        result = self.bandpass.apply(result)

        return result
