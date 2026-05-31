"""
threshold.py — Adaptive threshold spike detection.

Implements the median-based threshold estimator from Quiroga et al. (2004),
which is robust to firing rate changes and doesn't require manual tuning:

    threshold = -k × median(|x|) / 0.6745

where k is typically 4-5 and 0.6745 is the MAD-to-sigma conversion factor
for Gaussian noise. This estimates the noise floor without being contaminated
by spike waveforms (since spikes are rare events).

This is the same approach I used for spike detection in tetrode recordings
at UCLA's Mehta Lab, adapted here for high-density multi-electrode arrays.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class SpikeEvent:
    """A detected spike event."""
    channel: int              # Recording channel index
    timestamp: float          # Time in seconds
    sample_index: int         # Sample index in raw signal
    amplitude: float          # Peak amplitude
    waveform: np.ndarray      # Extracted waveform snippet
    threshold: float          # Threshold that was crossed


@dataclass
class DetectionConfig:
    """Configuration for spike detection."""
    threshold_factor: float = 4.0      # Multiplier for MAD-based threshold
    dead_time_ms: float = 1.0          # Refractory period after detection
    pre_samples: int = 10              # Samples before threshold crossing
    post_samples: int = 20             # Samples after threshold crossing
    align_to_peak: bool = True         # Re-align waveform to peak
    polarity: str = "negative"         # "negative", "positive", or "both"
    adaptive_window_s: float = 30.0    # Window for adaptive threshold update


class AdaptiveThresholdDetector:
    """
    Spike detector with adaptive threshold estimation.

    Uses the median absolute deviation (MAD) to estimate the noise floor,
    which is robust to changes in firing rate and non-stationarity.

    Example:
        >>> detector = AdaptiveThresholdDetector(sample_rate=30000)
        >>> spikes = detector.detect(raw_signal, channel=0)
        >>> print(f"Found {len(spikes)} spikes")
        >>> waveforms = np.array([s.waveform for s in spikes])
    """

    def __init__(
        self,
        sample_rate: float = 30000.0,
        config: Optional[DetectionConfig] = None,
    ):
        self.sample_rate = sample_rate
        self.config = config or DetectionConfig()
        self.dead_time_samples = int(
            self.config.dead_time_ms * sample_rate / 1000.0
        )

    def estimate_threshold(self, signal: np.ndarray) -> float:
        """
        Estimate detection threshold using median absolute deviation.

        The MAD estimator is robust because spikes are rare — they don't
        significantly affect the median. The 0.6745 factor converts MAD
        to standard deviation for Gaussian noise.
        """
        noise_estimate = np.median(np.abs(signal)) / 0.6745
        return self.config.threshold_factor * noise_estimate

    def detect(
        self,
        signal: np.ndarray,
        channel: int = 0,
    ) -> list[SpikeEvent]:
        """
        Detect spikes in a single-channel continuous recording.

        Args:
            signal: Raw voltage trace, shape [n_samples,]
            channel: Channel index for labeling.

        Returns:
            List of SpikeEvent objects with timestamps and waveforms.
        """
        n_samples = len(signal)
        threshold = self.estimate_threshold(signal)
        pre = self.config.pre_samples
        post = self.config.post_samples
        snippet_length = pre + post

        spikes = []
        i = pre  # Start after enough samples for a full pre-window

        while i < n_samples - post:
            # Check threshold crossing
            crossed = False
            if self.config.polarity in ("negative", "both"):
                crossed = crossed or (signal[i] < -threshold)
            if self.config.polarity in ("positive", "both"):
                crossed = crossed or (signal[i] > threshold)

            if crossed:
                # Extract waveform snippet
                waveform = signal[i - pre: i + post].copy()

                # Optionally align to peak
                peak_offset = 0
                if self.config.align_to_peak:
                    if self.config.polarity == "negative":
                        peak_offset = np.argmin(waveform) - pre
                    elif self.config.polarity == "positive":
                        peak_offset = np.argmax(waveform) - pre
                    else:
                        peak_offset = np.argmax(np.abs(waveform)) - pre

                    aligned_start = i - pre + peak_offset
                    if 0 <= aligned_start and aligned_start + snippet_length <= n_samples:
                        waveform = signal[aligned_start: aligned_start + snippet_length].copy()
                        i = aligned_start + pre  # Update position

                amplitude = np.min(waveform) if self.config.polarity == "negative" else np.max(waveform)
                timestamp = i / self.sample_rate

                spikes.append(SpikeEvent(
                    channel=channel,
                    timestamp=timestamp,
                    sample_index=i,
                    amplitude=amplitude,
                    waveform=waveform,
                    threshold=threshold,
                ))

                # Enforce dead time (refractory period)
                i += self.dead_time_samples
            else:
                i += 1

        return spikes

    def detect_multichannel(
        self,
        signals: np.ndarray,
    ) -> dict[int, list[SpikeEvent]]:
        """
        Detect spikes across all channels of a multi-electrode array.

        Args:
            signals: Multi-channel recording, shape [n_channels, n_samples]

        Returns:
            Dict mapping channel index to list of detected spikes.
        """
        all_spikes = {}
        for ch in range(signals.shape[0]):
            spikes = self.detect(signals[ch], channel=ch)
            all_spikes[ch] = spikes
            print(f"  Channel {ch:3d}: {len(spikes):5d} spikes "
                  f"(threshold={self.estimate_threshold(signals[ch]):.1f} µV)")

        total = sum(len(s) for s in all_spikes.values())
        print(f"  Total: {total} spikes across {signals.shape[0]} channels")
        return all_spikes


def compute_snr(waveforms: np.ndarray) -> float:
    """
    Compute signal-to-noise ratio for a set of spike waveforms.

    SNR = peak amplitude of mean waveform / std of residuals
    """
    mean_waveform = np.mean(waveforms, axis=0)
    residuals = waveforms - mean_waveform
    peak = np.max(np.abs(mean_waveform))
    noise = np.std(residuals)
    return peak / noise if noise > 0 else 0.0


def compute_isi_violations(
    timestamps: np.ndarray,
    refractory_ms: float = 1.5,
) -> float:
    """
    Compute fraction of inter-spike intervals that violate the refractory period.

    A well-sorted single neuron should have < 1% ISI violations.
    Higher rates suggest contamination from other neurons.
    """
    if len(timestamps) < 2:
        return 0.0
    isis = np.diff(timestamps) * 1000  # Convert to ms
    violations = np.sum(isis < refractory_ms)
    return violations / len(isis)
