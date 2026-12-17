"""
Landmark Normalization Module.
Provides translation-invariant (wrist-relative) and scale-invariant normalization
for dual-hand 3D landmarks.
"""
from typing import Tuple, Optional
import numpy as np


class LandmarkNormalizer:
    """
    Normalizes 3D hand landmarks:
    - Translation invariance: shifts landmarks so wrist is at origin (0, 0, 0).
    - Scale invariance: normalizes by the maximum distance from wrist (hand span).
    - Dual hand support: 21 landmarks * 3 coordinates * 2 hands = 126 features.
    """
    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.num_landmarks_per_hand = 21
        self.coords_per_landmark = 3
        self.hand_feature_dim = self.num_landmarks_per_hand * self.coords_per_landmark  # 63
        self.total_feature_dim = self.hand_feature_dim * 2  # 126

    def normalize_single_hand(self, hand_landmarks: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Normalize a single hand of shape (21, 3) or (63,).
        Returns:
            normalized_hand: np.ndarray of shape (21, 3)
            is_present: bool indicating whether the hand was detected (non-zero)
        """
        hand = np.asarray(hand_landmarks, dtype=np.float32).reshape(21, 3)
        # Check presence (if all coordinates are near zero, consider hand absent)
        if np.all(np.abs(hand) < self.eps) or np.all(hand == 0):
            return np.zeros((21, 3), dtype=np.float32), False

        wrist = hand[0:1, :]  # landmark 0 is wrist
        # Translation: wrist to origin
        translated = hand - wrist

        # Scale: max distance from wrist across all landmarks
        distances = np.linalg.norm(translated, axis=1)
        scale = np.max(distances)
        if scale < self.eps:
            scale = 1.0

        normalized = translated / scale
        return normalized.astype(np.float32), True

    def normalize_frame(
        self,
        left_hand: Optional[np.ndarray] = None,
        right_hand: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Normalize dual-hand landmarks for a single video frame.
        Args:
            left_hand: shape (21, 3) or (63,) or None
            right_hand: shape (21, 3) or (63,) or None
        Returns:
            features: np.ndarray of shape (126,) containing [left_hand_norm, right_hand_norm]
            presence: np.ndarray of shape (2,) indicating [left_present, right_present] as 0.0 or 1.0
        """
        if left_hand is None:
            left_hand = np.zeros((21, 3), dtype=np.float32)
        if right_hand is None:
            right_hand = np.zeros((21, 3), dtype=np.float32)

        left_norm, left_pres = self.normalize_single_hand(left_hand)
        right_norm, right_pres = self.normalize_single_hand(right_hand)

        features = np.concatenate([left_norm.flatten(), right_norm.flatten()], axis=0)
        presence = np.array([1.0 if left_pres else 0.0, 1.0 if right_pres else 0.0], dtype=np.float32)
        return features, presence

    def normalize_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """
        Normalize an entire sequence of dual-hand landmarks of shape (T, 126).
        Args:
            sequence: shape (T, 126)
        Returns:
            normalized_sequence: shape (T, 126)
        """
        seq = np.asarray(sequence, dtype=np.float32)
        T = seq.shape[0]
        out = np.zeros_like(seq)
        for t in range(T):
            left_raw = seq[t, :63].reshape(21, 3)
            right_raw = seq[t, 63:].reshape(21, 3)
            feats, _ = self.normalize_frame(left_raw, right_raw)
            out[t] = feats
        return out
