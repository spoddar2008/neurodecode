"""
synthetic.py — Generate realistic synthetic neural data for testing and prototyping.

Creates:
- Poisson-spiking neurons with tuning to kinematic variables
- Realistic firing rates and correlations
- Test datasets for decoder evaluation
- Population vector codes for reaching tasks
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class SyntheticDataset:
    """Generated synthetic neural dataset."""
    spikes: np.ndarray              # [n_samples, n_neurons] spike counts per bin
    kinematics: np.ndarray          # [n_samples, n_state] kinematic targets
    timestamps: np.ndarray          # [n_samples] time in seconds
    n_neurons: int
    n_samples: int
    bin_width: float
    n_dims: int = 4  # [pos_x, pos_y, vel_x, vel_y]


def generate_reaching_task_data(
    n_neurons: int = 96,
    n_reaches: int = 100,
    reach_duration: float = 1.0,
    bin_width: float = 0.05,
    base_firing_rate: float = 20.0,
    tuning_strength: float = 0.5,
    noise_fraction: float = 0.1,
    random_seed: Optional[int] = None,
) -> SyntheticDataset:
    """
    Generate synthetic neural data from a center-out reaching task.

    The model:
    - 8 reaching directions (0°, 45°, 90°, ..., 315°)
    - Each reach: move from center → target → back to center
    - Each neuron has preferred direction (uniform distribution)
    - Firing rate ∝ cosine(direction_error, tuning_strength)

    Args:
        n_neurons: Number of simulated neurons
        n_reaches: Number of reaching trials
        reach_duration: Duration of each reach (seconds)
        bin_width: Time bin width for spike counts (seconds)
        base_firing_rate: Baseline firing rate (spikes/second)
        tuning_strength: How much firing modulates with direction (0-1)
        noise_fraction: Fraction of neurons that are untuned noise
        random_seed: Random seed for reproducibility

    Returns:
        SyntheticDataset with spikes and kinematics
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    n_bins = int(reach_duration / bin_width)
    n_total_samples = n_reaches * n_bins

    # Generate kinematic trajectories (center-out reaching)
    directions = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    reach_ids = np.repeat(np.arange(n_reaches), n_bins)
    reach_directions = directions[reach_ids % len(directions)]

    # Kinematic trajectory: smooth reaching from center to target
    t_phase = np.tile(np.arange(n_bins) / n_bins, n_reaches)  # 0 to 1 per reach

    # Velocity profile: reaches accelerate then decelerate
    velocity_profile = np.sin(np.pi * t_phase)  # Bell-shaped velocity
    max_distance = 5.0  # cm

    # Position and velocity in 2D
    positions = max_distance * t_phase[:, np.newaxis] * np.array([
        np.cos(reach_directions),
        np.sin(reach_directions)
    ]).T
    velocities = max_distance * velocity_profile[:, np.newaxis] * np.array([
        np.cos(reach_directions),
        np.sin(reach_directions)
    ]).T

    kinematics = np.hstack([positions, velocities])  # [n_samples, 4]

    # Neuron preferred directions (random)
    preferred_directions = np.random.uniform(0, 2 * np.pi, n_neurons)
    is_tuned = np.random.binomial(1, 1 - noise_fraction, n_neurons).astype(bool)

    # Generate spike counts via Poisson process
    spikes = np.zeros((n_total_samples, n_neurons))

    for neuron_id in range(n_neurons):
        # Direction tuning (cosine function)
        direction_errors = reach_directions - preferred_directions[neuron_id]
        direction_errors = np.arctan2(
            np.sin(direction_errors), np.cos(direction_errors)
        )  # Wrap to [-pi, pi]

        # Firing rate modulation
        if is_tuned[neuron_id]:
            # Cosine tuning
            firing_rates = (
                base_firing_rate * (
                    1 + tuning_strength * np.cos(direction_errors)
                )
            )
        else:
            # Untuned noise neuron
            firing_rates = base_firing_rate * np.ones_like(reach_directions)

        # Add speed modulation
        speed = np.linalg.norm(velocities, axis=1)
        firing_rates = firing_rates * (1 + 0.5 * speed / max_distance)

        # Ensure non-negative rates
        firing_rates = np.maximum(firing_rates, 0.1)

        # Generate Poisson spike counts
        spike_counts = np.random.poisson(firing_rates * bin_width)
        spikes[:, neuron_id] = spike_counts

    # Timestamps
    timestamps = np.arange(n_total_samples) * bin_width

    return SyntheticDataset(
        spikes=spikes.astype(np.float32),
        kinematics=kinematics.astype(np.float32),
        timestamps=timestamps,
        n_neurons=n_neurons,
        n_samples=n_total_samples,
        bin_width=bin_width,
    )


def generate_random_walk_data(
    n_neurons: int = 96,
    n_samples: int = 1000,
    bin_width: float = 0.05,
    base_firing_rate: float = 20.0,
    noise_level: float = 0.5,
    random_seed: Optional[int] = None,
) -> SyntheticDataset:
    """
    Generate synthetic data from random walk kinematics.

    Simpler than reaching task — just 2D random walk.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    # Random walk kinematics
    velocity = np.random.randn(n_samples, 2) * noise_level
    position = np.cumsum(velocity, axis=0)

    kinematics = np.hstack([position, velocity])

    # Simple neurons: just add noise
    spikes = np.random.poisson(
        base_firing_rate * bin_width,
        (n_samples, n_neurons)
    ).astype(np.float32)

    timestamps = np.arange(n_samples) * bin_width

    return SyntheticDataset(
        spikes=spikes,
        kinematics=kinematics.astype(np.float32),
        timestamps=timestamps,
        n_neurons=n_neurons,
        n_samples=n_samples,
        bin_width=bin_width,
    )


