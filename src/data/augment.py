"""
Landmark Augmentation Module.
Provides 3D spatial rotation, scaling, Gaussian jitter noise,
temporal time-warping, and random frame dropout on sequences of shape (T, 126).
"""
import math
from typing import Optional, Tuple
import numpy as np


class LandmarkAugmentor:
    """
    Applies realistic physical and sensor augmentations directly to landmark coordinate sequences.
    """
    def __init__(
        self,
        rotation_deg: float = 12.0,
        scale_range: Tuple[float, float] = (0.88, 1.12),
        jitter_sigma: float = 0.012,
        time_warp_factor: float = 0.15,
        frame_drop_prob: float = 0.05,
        seed: Optional[int] = None
    ):
        self.rotation_deg = rotation_deg
        self.scale_range = scale_range
        self.jitter_sigma = jitter_sigma
        self.time_warp_factor = time_warp_factor
        self.frame_drop_prob = frame_drop_prob
        self.rng = np.random.default_rng(seed)

    def _random_rotation_matrix(self) -> np.ndarray:
        """Create a small 3D rotation matrix (yaw, pitch, roll)."""
        angles = np.radians(self.rng.uniform(-self.rotation_deg, self.rotation_deg, size=3))
        rx, ry, rz = angles

        # Rx
        Rx = np.array([
            [1, 0, 0],
            [0, math.cos(rx), -math.sin(rx)],
            [0, math.sin(rx), math.cos(rx)]
        ])
        # Ry
        Ry = np.array([
            [math.cos(ry), 0, math.sin(ry)],
            [0, 1, 0],
            [-math.sin(ry), 0, math.cos(ry)]
        ])
        # Rz
        Rz = np.array([
            [math.cos(rz), -math.sin(rz), 0],
            [math.sin(rz), math.cos(rz), 0],
            [0, 0, 1]
        ])
        return (Rz @ Ry @ Rx).astype(np.float32)

    def rotate(self, sequence: np.ndarray) -> np.ndarray:
        """Apply random 3D rotation to each hand in the sequence (vectorized)."""
        seq = sequence.copy()
        R = self._random_rotation_matrix()
        T = len(seq)
        for s in (0, 63):
            pts = seq[:, s:s + 63].reshape(T, 21, 3)
            mask = np.any(np.abs(pts) > 1e-6, axis=(1, 2))
            if np.any(mask):
                pts[mask] = pts[mask] @ R.T
                seq[:, s:s + 63] = pts.reshape(T, 63)
        return seq

    def scale(self, sequence: np.ndarray) -> np.ndarray:
        """Scale landmark coordinates uniformly."""
        scale_factor = self.rng.uniform(self.scale_range[0], self.scale_range[1])
        return (sequence * scale_factor).astype(np.float32)

    def jitter(self, sequence: np.ndarray) -> np.ndarray:
        """Add zero-mean Gaussian jitter noise to non-zero landmarks."""
        mask = (np.abs(sequence) > 1e-6).astype(np.float32)
        noise = self.rng.normal(0.0, self.jitter_sigma, size=sequence.shape).astype(np.float32)
        return (sequence + noise * mask).astype(np.float32)

    def time_warp(self, sequence: np.ndarray) -> np.ndarray:
        """
        Smooth non-linear time warping along sequence timeline.
        """
        T = len(sequence)
        if T <= 4:
            return sequence

        warp_speed = 1.0 + self.rng.uniform(-self.time_warp_factor, self.time_warp_factor)
        # Generate non-linear warped timeline
        orig_t = np.linspace(0, 1, T)
        # Power law / polynomial curve for non-linear speed change
        warped_t = np.power(orig_t, warp_speed)
        warped_t = (warped_t - warped_t[0]) / (warped_t[-1] - warped_t[0] + 1e-8)
        target_t = orig_t

        warped_seq = np.zeros_like(sequence)
        for d in range(sequence.shape[1]):
            warped_seq[:, d] = np.interp(target_t, warped_t, sequence[:, d])

        return warped_seq.astype(np.float32)

    def random_frame_drop(self, sequence: np.ndarray) -> np.ndarray:
        """Randomly drop (zero-out) occasional frames to simulate temporary sensor occlusion."""
        seq = sequence.copy()
        T = len(seq)
        for t in range(T):
            if self.rng.random() < self.frame_drop_prob:
                seq[t] = 0.0
        return seq

    def augment(self, sequence: np.ndarray) -> np.ndarray:
        """
        Apply composite random augmentations.
        """
        seq = sequence.copy()
        if self.rotation_deg > 0:
            seq = self.rotate(seq)
        if self.scale_range != (1.0, 1.0):
            seq = self.scale(seq)
        if self.jitter_sigma > 0:
            seq = self.jitter(seq)
        if self.time_warp_factor > 0:
            seq = self.time_warp(seq)
        if self.frame_drop_prob > 0:
            seq = self.random_frame_drop(seq)
        return seq
