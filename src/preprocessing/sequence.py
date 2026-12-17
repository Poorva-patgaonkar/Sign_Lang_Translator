"""
Sequence Processing Module.
Handles temporal sequence interpolation, missed-detection gap filling,
length standardization to 30 frames, and real-time FIFO rolling buffers.
"""
from typing import Optional, Deque
from collections import deque
import numpy as np


class SequenceProcessor:
    """
    Standardizes sequence length and repairs missed frame detections.
    """
    def __init__(self, target_length: int = 30, feature_dim: int = 126, max_interpolation_gap: int = 5):
        self.target_length = target_length
        self.feature_dim = feature_dim
        self.max_interpolation_gap = max_interpolation_gap

    def interpolate_missing_detections(self, sequence: np.ndarray) -> np.ndarray:
        """
        Linearly interpolate across missed frames where hands temporarily dropped out.
        Works separately for left hand (0:63) and right hand (63:126).
        """
        seq = np.asarray(sequence, dtype=np.float32).copy()
        T = len(seq)
        if T <= 2:
            return seq

        for hand_slice in [slice(0, 63), slice(63, 126)]:
            hand_data = seq[:, hand_slice]
            # Hand is present if any feature is non-zero
            is_present = np.any(np.abs(hand_data) > 1e-6, axis=1)

            present_indices = np.where(is_present)[0]
            if len(present_indices) == 0:
                continue

            # Interpolate internal gaps
            for i in range(len(present_indices) - 1):
                start_idx = present_indices[i]
                end_idx = present_indices[i + 1]
                gap = end_idx - start_idx - 1
                if 0 < gap <= self.max_interpolation_gap:
                    # Linear interpolation across the gap
                    alphas = np.linspace(0, 1, gap + 2)[1:-1, None]
                    start_val = hand_data[start_idx:start_idx + 1]
                    end_val = hand_data[end_idx:end_idx + 1]
                    seq[start_idx + 1:end_idx, hand_slice] = (1 - alphas) * start_val + alphas * end_val

        return seq

    def standardize_length(self, sequence: np.ndarray) -> np.ndarray:
        """
        Resample or pad/truncate sequence to exactly self.target_length frames.
        Uses temporal linear interpolation for continuous smooth resampled trajectory.
        """
        seq = np.asarray(sequence, dtype=np.float32)
        T = len(seq)
        if T == self.target_length:
            return seq

        if T == 0:
            return np.zeros((self.target_length, self.feature_dim), dtype=np.float32)

        if T == 1:
            # Repeat static frame across the whole sequence
            return np.repeat(seq, self.target_length, axis=0)

        # Temporal linear interpolation
        orig_indices = np.linspace(0, T - 1, num=T)
        target_indices = np.linspace(0, T - 1, num=self.target_length)

        resampled = np.zeros((self.target_length, seq.shape[1]), dtype=np.float32)
        for d in range(seq.shape[1]):
            resampled[:, d] = np.interp(target_indices, orig_indices, seq[:, d])

        return resampled

    def process(self, sequence: np.ndarray, interpolate_gaps: bool = True) -> np.ndarray:
        """
        Full pipeline: interpolate internal missed detections, then standardize length to 30 frames.
        """
        if interpolate_gaps:
            sequence = self.interpolate_missing_detections(sequence)
        return self.standardize_length(sequence)


class RollingSequenceBuffer:
    """
    Fixed-size FIFO rolling window of frames for real-time inference.
    """
    def __init__(self, buffer_size: int = 30, feature_dim: int = 126):
        self.buffer_size = buffer_size
        self.feature_dim = feature_dim
        self.buffer: Deque[np.ndarray] = deque(maxlen=buffer_size)

    def append(self, frame_features: np.ndarray):
        """Append a single frame feature vector of shape (126,)."""
        feats = np.asarray(frame_features, dtype=np.float32).flatten()
        if len(feats) != self.feature_dim:
            raise ValueError(f"Expected feature dim {self.feature_dim}, got {len(feats)}")
        self.buffer.append(feats)

    def is_ready(self, min_frames: Optional[int] = None) -> bool:
        """Check if buffer has accumulated target frames (or at least min_frames if specified)."""
        target = min_frames if min_frames is not None else self.buffer_size
        return len(self.buffer) >= target

    def get_sequence(self) -> Optional[np.ndarray]:
        """Return (30, 126) numpy array. If buffer has >= 1 frames, pads/repeats to 30 frames."""
        if len(self.buffer) == 0:
            return None
        frames = list(self.buffer)
        if len(frames) >= self.buffer_size:
            return np.array(frames[-self.buffer_size:], dtype=np.float32)
        # Pad by repeating the latest frame to reach target 30 frames
        last_frame = frames[-1]
        pad_count = self.buffer_size - len(frames)
        padded = frames + [last_frame] * pad_count
        return np.array(padded, dtype=np.float32)

    def clear(self):
        """Reset the buffer."""
        self.buffer.clear()
