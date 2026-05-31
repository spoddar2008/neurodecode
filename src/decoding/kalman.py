"""
kalman.py — Kalman Filter decoder for brain-computer interfaces.

The Kalman filter is the workhorse of clinical BCI decoding (Gilja et al., 2012).
It models the relationship between neural firing rates and kinematic state
(position, velocity) as a linear-Gaussian state-space model:

    State model:      x_t = A @ x_{t-1} + w_t,   w_t ~ N(0, W)
    Observation model: z_t = H @ x_t + q_t,       q_t ~ N(0, Q)

Where:
    x_t = kinematic state (e.g., [pos_x, pos_y, vel_x, vel_y, 1])
    z_t = neural observations (binned spike counts per neuron)
    A   = state transition matrix (learned from training data)
    H   = observation matrix mapping state to expected neural activity
    W   = state noise covariance
    Q   = observation noise covariance
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class KalmanState:
    """Current state of the Kalman filter."""
    x: np.ndarray           # State estimate [n_state, 1]
    P: np.ndarray           # State covariance [n_state, n_state]
    timestamp: float = 0.0


@dataclass
class KalmanParams:
    """Learned parameters of the Kalman filter."""
    A: np.ndarray      # State transition [n_state, n_state]
    W: np.ndarray      # State noise covariance [n_state, n_state]
    H: np.ndarray      # Observation matrix [n_neurons, n_state]
    Q: np.ndarray      # Observation noise covariance [n_neurons, n_neurons]


class KalmanDecoder:
    """
    Kalman filter for real-time neural decoding.

    Decodes continuous kinematic variables (cursor position, velocity)
    from binned neural spike counts.

    Example:
        >>> decoder = KalmanDecoder(n_state=5, n_neurons=96)
        >>> decoder.fit(neural_train, kinematics_train)
        >>> # Real-time loop
        >>> for spike_counts in streaming_data:
        ...     state = decoder.predict(spike_counts)
        ...     cursor_velocity = state.x[2:4]  # vel_x, vel_y
    """

    def __init__(
        self,
        n_state: int = 5,
        n_neurons: int = 96,
        dt: float = 0.05,
    ):
        """
        Args:
            n_state: Dimensionality of state vector.
                     Default 5: [pos_x, pos_y, vel_x, vel_y, offset]
            n_neurons: Number of recorded neurons.
            dt: Time bin width in seconds (default 50ms).
        """
        self.n_state = n_state
        self.n_neurons = n_neurons
        self.dt = dt
        self.params: Optional[KalmanParams] = None
        self.state: Optional[KalmanState] = None

    def fit(
        self,
        neural_data: np.ndarray,
        kinematics: np.ndarray,
    ) -> "KalmanDecoder":
        """
        Learn Kalman filter parameters from training data.

        Args:
            neural_data: Binned spike counts, shape [n_timebins, n_neurons]
            kinematics: Kinematic state, shape [n_timebins, n_state]

        Returns:
            self (for chaining)
        """
        assert neural_data.shape[0] == kinematics.shape[0], "Time dimension mismatch"
        T = neural_data.shape[0]

        # State model parameters: x_t = A @ x_{t-1} + noise
        # Solve via least squares: X2 = A @ X1
        X1 = kinematics[:-1].T  # [n_state, T-1]
        X2 = kinematics[1:].T   # [n_state, T-1]

        A = X2 @ np.linalg.pinv(X1)

        # State noise covariance
        residuals = X2 - A @ X1
        W = (residuals @ residuals.T) / (T - 1)

        # Observation model: z_t = H @ x_t + noise
        Z = neural_data.T       # [n_neurons, T]
        X = kinematics.T        # [n_state, T]

        H = Z @ np.linalg.pinv(X)

        # Observation noise covariance
        obs_residuals = Z - H @ X
        Q = (obs_residuals @ obs_residuals.T) / T

        # Regularize Q to ensure positive definiteness
        Q += np.eye(self.n_neurons) * 1e-6

        self.params = KalmanParams(A=A, W=W, H=H, Q=Q)
        self.n_neurons = neural_data.shape[1]

        # Initialize state
        self.reset(initial_state=kinematics[0])

        return self

    def reset(self, initial_state: Optional[np.ndarray] = None):
        """Reset the filter state."""
        if initial_state is not None:
            x0 = initial_state.reshape(-1, 1)
        else:
            x0 = np.zeros((self.n_state, 1))

        self.state = KalmanState(
            x=x0,
            P=np.eye(self.n_state) * 1.0,
        )

    def predict(self, spike_counts: np.ndarray) -> KalmanState:
        """
        One-step Kalman filter update given new neural observations.

        This is the core real-time operation: runs in O(n_state² + n_neurons²).

        Args:
            spike_counts: Neural observations for this time bin [n_neurons,]

        Returns:
            Updated KalmanState with new position/velocity estimate.
        """
        assert self.params is not None, "Must call fit() before predict()"
        assert self.state is not None, "Must call reset() before predict()"

        A, W, H, Q = self.params.A, self.params.W, self.params.H, self.params.Q
        z = spike_counts.reshape(-1, 1)

        # === PREDICT STEP ===
        # Prior state estimate
        x_prior = A @ self.state.x
        P_prior = A @ self.state.P @ A.T + W

        # === UPDATE STEP ===
        # Innovation (prediction error)
        innovation = z - H @ x_prior

        # Innovation covariance
        S = H @ P_prior @ H.T + Q

        # Kalman gain
        K = P_prior @ H.T @ np.linalg.inv(S)

        # Posterior state estimate
        x_post = x_prior + K @ innovation
        P_post = (np.eye(self.n_state) - K @ H) @ P_prior

        # Update state
        self.state = KalmanState(
            x=x_post,
            P=P_post,
            timestamp=self.state.timestamp + self.dt,
        )

        return self.state

    def decode_offline(self, neural_data: np.ndarray) -> np.ndarray:
        """
        Decode an entire sequence offline (for evaluation).

        Args:
            neural_data: [n_timebins, n_neurons]

        Returns:
            Decoded kinematics [n_timebins, n_state]
        """
        self.reset()
        decoded = np.zeros((neural_data.shape[0], self.n_state))

        for t in range(neural_data.shape[0]):
            state = self.predict(neural_data[t])
            decoded[t] = state.x.flatten()

        return decoded

    def evaluate(
        self,
        neural_data: np.ndarray,
        true_kinematics: np.ndarray,
    ) -> dict:
        """
        Evaluate decoder performance.

        Returns:
            Dict with R² per state dimension, MSE, and correlation.
        """
        decoded = self.decode_offline(neural_data)
        n_dims = min(decoded.shape[1], true_kinematics.shape[1])

        results = {}
        for dim in range(n_dims):
            y_true = true_kinematics[:, dim]
            y_pred = decoded[:, dim]

            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

            corr = np.corrcoef(y_true, y_pred)[0, 1]

            results[f"dim_{dim}_r2"] = r2
            results[f"dim_{dim}_corr"] = corr

        results["mean_r2"] = np.mean([v for k, v in results.items() if "r2" in k])

        return results
