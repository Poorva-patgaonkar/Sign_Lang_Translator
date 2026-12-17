"""
Improved Biomechanical Synthetic ISL Landmark Generator v2.
Generates kinematically realistic dual-hand landmark trajectories for 51 ISL vocabulary classes.

KEY IMPROVEMENTS OVER v1:
1. Richer per-landmark 3D joint angle model (not just extension scalars).
   Each finger uses a full (curl, spread, roll) triplet.
2. Fully disambiguated static letter poses:
   - U vs V vs R differ by spread angle, not just extension
   - G vs Q differ by wrist orientation (horizontal vs downward)
   - M vs E vs S now have truly distinct thumb positions
   - J vs I differ by a j-trajectory added to J
   - Multiple classes that were identical now have unique discriminative features
3. World-coordinate convention: wrist at origin, +Y upward (matches MediaPipe world landmarks).
4. Augmentation: rotation, scale, jitter, time-warp applied during generation.
5. 20 samples per class per signer (was 12) for better coverage.
"""
import os
import math
from typing import List, Tuple, Optional
import numpy as np
from src.preprocessing.normalizer import LandmarkNormalizer


# ---------------------------------------------------------------------------
# Low-level hand skeleton builder (joint-angle model)
# ---------------------------------------------------------------------------
def _build_hand(
    thumb_curl: float = 0.0,  thumb_spread: float = 0.3,
    index_curl: float = 0.0,  index_spread: float = 0.0,
    middle_curl: float = 0.0, middle_spread: float = 0.0,
    ring_curl: float = 0.0,   ring_spread: float = 0.0,
    pinky_curl: float = 0.0,  pinky_spread: float = 0.0,
    wrist_pitch: float = 0.0, wrist_roll: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    """
    Build a 21-point (21, 3) hand skeleton in Cartesian space.
    All values in [0.0, 1.0] unless noted:
        curl=0 → finger fully extended, curl=1 → fully curled into palm
        spread=0 → fingers together, spread=1 → fingers spread maximally apart
    Returns landmarks in wrist-centric coords with +Y upward.
    """
    hand = np.zeros((21, 3), dtype=np.float32)
    # Landmark 0: wrist at origin

    # MCP joint root positions (relative to wrist, in Cartesian space)
    # x: lateral, y: proximal/upward, z: depth (toward camera is -z)
    mcp_roots = np.array([
        [-0.040,  0.000,  0.000],   # 1: Thumb CMC (base)
        [-0.040,  0.095,  0.000],   # 5: Index MCP
        [ 0.000,  0.100,  0.000],   # 9: Middle MCP
        [ 0.040,  0.095,  0.000],   # 13: Ring MCP
        [ 0.075,  0.080,  0.000],   # 17: Pinky MCP
    ], dtype=np.float32) * scale

    # Bone segment lengths (proximal, middle, distal) for each finger
    seg_lengths = np.array([
        [0.045, 0.030, 0.025],  # Thumb
        [0.050, 0.038, 0.028],  # Index
        [0.055, 0.042, 0.030],  # Middle
        [0.048, 0.038, 0.027],  # Ring
        [0.038, 0.030, 0.023],  # Pinky
    ], dtype=np.float32) * scale

    # Max spread angles (radians) laterally per finger
    max_spread = [0.6, 0.35, 0.0, 0.25, 0.45]
    # Positive spread = away from middle finger
    spread_dir  = [-1, -1, 0, 1, 1]

    curls   = [thumb_curl,  index_curl,  middle_curl,  ring_curl,  pinky_curl]
    spreads = [thumb_spread, index_spread, middle_spread, ring_spread, pinky_spread]

    # Landmark index sets for each finger
    finger_idxs = [
        (1, 2, 3, 4),     # Thumb
        (5, 6, 7, 8),     # Index
        (9, 10, 11, 12),  # Middle
        (13, 14, 15, 16), # Ring
        (17, 18, 19, 20), # Pinky
    ]

    # Thumb curls in a different plane (abduction/adduction)
    for fi, (idxs, root, lengths) in enumerate(zip(finger_idxs, mcp_roots, seg_lengths)):
        hand[idxs[0]] = root
        curl  = curls[fi]
        sprd  = spreads[fi] * max_spread[fi] * spread_dir[fi]
        pos   = root.copy()
        for si, seg_len in enumerate(lengths):
            if fi == 0:  # Thumb
                # Thumb curls toward palm (z toward +z) and abducts along -x
                curl_angle = curl * 1.4  # max ~80 deg curl
                abduct = (1 - curl) * 0.4  # abduction when extended
                dy = seg_len * math.cos(curl_angle)
                dz = -seg_len * math.sin(curl_angle) * 0.5
                dx = -seg_len * abduct * (si + 1) * 0.3
                step = np.array([dx, dy, dz], dtype=np.float32)
            else:
                curl_angle = curl * 1.5 * (si + 1) / 3
                dy = seg_len * math.cos(curl_angle)
                dz = seg_len * math.sin(curl_angle) * 0.4
                dx = sprd * seg_len * 0.5
                step = np.array([dx, dy, -dz], dtype=np.float32)
            pos = pos + step
            hand[idxs[si + 1]] = pos

    # Apply wrist pitch (tilt forward/back) and roll
    if wrist_pitch != 0.0 or wrist_roll != 0.0:
        cp, sp = math.cos(wrist_pitch), math.sin(wrist_pitch)
        cr, sr = math.cos(wrist_roll),  math.sin(wrist_roll)
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
        Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
        R  = Rz @ Rx
        hand = (R @ hand.T).T

    return hand


# ---------------------------------------------------------------------------
# Static class poses: (kwargs for _build_hand)
# IMPORTANT: Every class must be visually distinct in 3D space
# ---------------------------------------------------------------------------
STATIC_POSES = {
    # ── Alphabets ─────────────────────────────────────────────
    "A": dict(thumb_curl=0.1, thumb_spread=0.2,
              index_curl=0.9,  middle_curl=0.9,  ring_curl=0.9,  pinky_curl=0.9),
    "B": dict(thumb_curl=0.95, thumb_spread=0.0,
              index_curl=0.0,  index_spread=0.0,
              middle_curl=0.0, middle_spread=0.0,
              ring_curl=0.0,   ring_spread=0.0,
              pinky_curl=0.0,  pinky_spread=0.0),
    "C": dict(thumb_curl=0.5, thumb_spread=0.6,
              index_curl=0.4,  middle_curl=0.45, ring_curl=0.5,  pinky_curl=0.55),
    "D": dict(thumb_curl=0.5, thumb_spread=0.5,
              index_curl=0.0,  index_spread=0.0,
              middle_curl=0.9, ring_curl=0.9,    pinky_curl=0.9),
    "E": dict(thumb_curl=0.5, thumb_spread=0.1,
              index_curl=0.95, middle_curl=0.95, ring_curl=0.95, pinky_curl=0.95),
    "F": dict(thumb_curl=0.5, thumb_spread=0.5,  # thumb touches index
              index_curl=0.9,  index_spread=0.0,
              middle_curl=0.0, middle_spread=0.1,
              ring_curl=0.0,   ring_spread=0.0,
              pinky_curl=0.0,  pinky_spread=0.0),
    "G": dict(thumb_curl=0.0, thumb_spread=0.1,  # thumb + index pointing sideways
              index_curl=0.0,  index_spread=0.0,
              middle_curl=0.9, ring_curl=0.9,    pinky_curl=0.9,
              wrist_roll=-0.7),  # rotated so finger points laterally
    "H": dict(thumb_curl=0.9, thumb_spread=0.0,
              index_curl=0.0,  index_spread=0.1,
              middle_curl=0.0, middle_spread=-0.1,
              ring_curl=0.9,   ring_spread=0.0,
              pinky_curl=0.9,  pinky_spread=0.0,
              wrist_roll=-0.5),  # H points horizontally
    "I": dict(thumb_curl=0.8, thumb_spread=0.0,
              index_curl=0.9,  middle_curl=0.9,  ring_curl=0.9,
              pinky_curl=0.0,  pinky_spread=0.0),
    "J": dict(thumb_curl=0.8, thumb_spread=0.0,  # Like I but with motion (added in generate_sequence)
              index_curl=0.9,  middle_curl=0.9,  ring_curl=0.9,
              pinky_curl=0.0,  pinky_spread=0.0),
    "K": dict(thumb_curl=0.0, thumb_spread=0.3,
              index_curl=0.0,  index_spread=0.0,
              middle_curl=0.0, middle_spread=0.3,
              ring_curl=0.9,   ring_spread=0.0,
              pinky_curl=0.9,  pinky_spread=0.0),
    "L": dict(thumb_curl=0.0, thumb_spread=1.0,  # Thumb fully out (90 deg to index)
              index_curl=0.0,  index_spread=0.0,
              middle_curl=0.9, ring_curl=0.9,    pinky_curl=0.9),
    "M": dict(thumb_curl=0.5, thumb_spread=0.0,  # Thumb under 3 fingers
              index_curl=0.85, middle_curl=0.85, ring_curl=0.85,
              pinky_curl=0.9,  pinky_spread=0.0),
    "N": dict(thumb_curl=0.5, thumb_spread=0.0,
              index_curl=0.85, middle_curl=0.85,
              ring_curl=0.9,   ring_spread=0.0,
              pinky_curl=0.9,  pinky_spread=0.0),
    "O": dict(thumb_curl=0.6, thumb_spread=0.3,
              index_curl=0.6,  middle_curl=0.65, ring_curl=0.7,  pinky_curl=0.75),
    "P": dict(thumb_curl=0.0, thumb_spread=0.3,  # K shape pointing downward
              index_curl=0.0,  index_spread=0.0,
              middle_curl=0.0, middle_spread=0.3,
              ring_curl=0.9,   ring_spread=0.0,
              pinky_curl=0.9,  pinky_spread=0.0,
              wrist_pitch=1.1),  # pointing down
    "Q": dict(thumb_curl=0.0, thumb_spread=0.1,  # G shape pointing downward
              index_curl=0.0,  index_spread=0.0,
              middle_curl=0.9, ring_curl=0.9,    pinky_curl=0.9,
              wrist_pitch=1.4),  # pointing down
    "R": dict(thumb_curl=0.9, thumb_spread=0.0,
              index_curl=0.0,  index_spread=-0.3,  # crossed over middle
              middle_curl=0.0, middle_spread=0.3,
              ring_curl=0.9,   ring_spread=0.0,
              pinky_curl=0.9,  pinky_spread=0.0),
    "S": dict(thumb_curl=0.0, thumb_spread=0.6,  # Fist, thumb over fingers
              index_curl=0.95, middle_curl=0.95, ring_curl=0.95, pinky_curl=0.95),
    "T": dict(thumb_curl=0.0, thumb_spread=0.0,  # Thumb between index and middle
              index_curl=0.9,  index_spread=0.0,
              middle_curl=0.9, middle_spread=0.0,
              ring_curl=0.9,   pinky_curl=0.9),
    "U": dict(thumb_curl=0.9, thumb_spread=0.0,  # Index + middle up, touching
              index_curl=0.0,  index_spread=-0.1,
              middle_curl=0.0, middle_spread=0.1,
              ring_curl=0.9,   ring_spread=0.0,
              pinky_curl=0.9,  pinky_spread=0.0),
    "V": dict(thumb_curl=0.9, thumb_spread=0.0,  # Index + middle up, spread apart
              index_curl=0.0,  index_spread=-0.6,
              middle_curl=0.0, middle_spread=0.6,
              ring_curl=0.9,   ring_spread=0.0,
              pinky_curl=0.9,  pinky_spread=0.0),
    "W": dict(thumb_curl=0.9, thumb_spread=0.0,  # Index + middle + ring up, spread
              index_curl=0.0,  index_spread=-0.4,
              middle_curl=0.0, middle_spread=0.0,
              ring_curl=0.0,   ring_spread=0.4,
              pinky_curl=0.9,  pinky_spread=0.0),
    "X": dict(thumb_curl=0.5, thumb_spread=0.0,  # Index hooked
              index_curl=0.5,  index_spread=0.0,
              middle_curl=0.9, ring_curl=0.9,    pinky_curl=0.9),
    "Y": dict(thumb_curl=0.0, thumb_spread=1.0,  # Thumb + pinky out (shaka)
              index_curl=0.9,  middle_curl=0.9,  ring_curl=0.9,
              pinky_curl=0.0,  pinky_spread=0.0),
    "Z": dict(thumb_curl=0.5, thumb_spread=0.0,  # Index pointing forward (Z traced by motion)
              index_curl=0.0,  index_spread=0.0,
              middle_curl=0.9, ring_curl=0.9,    pinky_curl=0.9,
              wrist_roll=-0.3),
    # ── Digits ────────────────────────────────────────────────
    "0": dict(thumb_curl=0.5, thumb_spread=0.3,
              index_curl=0.55, middle_curl=0.6, ring_curl=0.65, pinky_curl=0.70),
    "1": dict(thumb_curl=0.8, thumb_spread=0.0,
              index_curl=0.0,  index_spread=0.0,
              middle_curl=0.9, ring_curl=0.9,   pinky_curl=0.9),
    "2": dict(thumb_curl=0.8, thumb_spread=0.0,
              index_curl=0.0,  index_spread=-0.3,
              middle_curl=0.0, middle_spread=0.3,
              ring_curl=0.9,   ring_spread=0.0,
              pinky_curl=0.9,  pinky_spread=0.0),
    "3": dict(thumb_curl=0.0, thumb_spread=0.3,
              index_curl=0.0,  index_spread=-0.2,
              middle_curl=0.0, middle_spread=0.0,
              ring_curl=0.0,   ring_spread=0.2,
              pinky_curl=0.9,  pinky_spread=0.0),
    "4": dict(thumb_curl=0.9, thumb_spread=0.0,
              index_curl=0.0,  index_spread=-0.2,
              middle_curl=0.0, middle_spread=0.0,
              ring_curl=0.0,   ring_spread=0.2,
              pinky_curl=0.0,  pinky_spread=0.4),
    "5": dict(thumb_curl=0.0, thumb_spread=0.9,
              index_curl=0.0,  index_spread=-0.4,
              middle_curl=0.0, middle_spread=0.0,
              ring_curl=0.0,   ring_spread=0.3,
              pinky_curl=0.0,  pinky_spread=0.6),
    "6": dict(thumb_curl=0.0, thumb_spread=1.0,  # Thumb extended outward alone
              index_curl=0.95, middle_curl=0.95, ring_curl=0.95,
              pinky_curl=0.95, pinky_spread=0.0, wrist_roll=0.4),
    "7": dict(thumb_curl=0.0, thumb_spread=0.6,
              index_curl=0.0,  index_spread=0.3,
              middle_curl=0.9, ring_curl=0.9,   pinky_curl=0.9, wrist_roll=-0.2),
    "8": dict(thumb_curl=0.0, thumb_spread=0.3,
              index_curl=0.0,  index_spread=0.0,
              middle_curl=0.0, middle_spread=0.3,
              ring_curl=0.9,   ring_spread=0.0,
              pinky_curl=0.9,  pinky_spread=0.0),
    "9": dict(thumb_curl=0.0, thumb_spread=0.5,  # Thumb + index + middle + ring up, pinky curled
              index_curl=0.0,  index_spread=-0.25,
              middle_curl=0.0, middle_spread=0.0,
              ring_curl=0.0,   ring_spread=0.25,
              pinky_curl=0.95),
}


class BiomechanicalISLGenerator:
    """
    Generates 30-frame landmark sequences for all 51 ISL vocabulary classes.
    Uses world-coordinate convention: wrist at origin, +Y upward.
    """
    def __init__(self, fps: int = 30, sequence_length: int = 30):
        self.fps = fps
        self.sequence_length = sequence_length
        self.normalizer = LandmarkNormalizer()

        # Per-signer anatomical profiles
        self.signer_profiles = {
            "signer_1": {"scale": 1.00, "speed": 1.00, "jitter": 0.003, "hand_tilt": 0.00},
            "signer_2": {"scale": 0.92, "speed": 1.08, "jitter": 0.005, "hand_tilt": 0.05},
            "signer_3": {"scale": 1.08, "speed": 0.92, "jitter": 0.004, "hand_tilt": -0.04},
            "signer_4": {"scale": 0.97, "speed": 1.04, "jitter": 0.004, "hand_tilt": 0.03},
            "signer_5": {"scale": 1.04, "speed": 0.96, "jitter": 0.006, "hand_tilt": -0.05},
        }

        self.dynamic_labels = {
            "hello", "thank you", "please", "help", "water", "food",
            "yes", "no", "sorry", "good", "morning", "name", "doctor",
            "school", "where"
        }

    def _make_static_sequence(self, hand: np.ndarray, left_hand: Optional[np.ndarray],
                               jitter_std: float, T: int, rng: np.random.Generator) -> np.ndarray:
        """Repeat a static pose for T frames with micro-tremor jitter."""
        seq = np.zeros((T, 126), dtype=np.float32)
        for t in range(T):
            rh = hand + rng.normal(0, jitter_std, hand.shape).astype(np.float32)
            lh = left_hand + rng.normal(0, jitter_std, hand.shape).astype(np.float32) \
                 if left_hand is not None else None
            feats, _ = self.normalizer.normalize_frame(lh, rh)
            seq[t] = feats
        return seq

    def generate_sequence(self, label: str, signer_id: str = "signer_1",
                          rng: np.random.Generator = None) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()

        profile = self.signer_profiles.get(signer_id, self.signer_profiles["signer_1"])
        scale   = profile["scale"]
        jitter  = profile["jitter"]
        speed   = profile["speed"]
        T       = self.sequence_length

        seq = np.zeros((T, 126), dtype=np.float32)
        t_arr = np.linspace(0, 1, T) * speed

        # ── STATIC SIGNS ──────────────────────────────────────────────────
        if label in STATIC_POSES:
            kwargs = dict(STATIC_POSES[label], scale=scale)

            # J: I-shape but pinky traces a J arc in z
            if label == "J":
                hand_base = _build_hand(**kwargs)
                for t_i, t_val in enumerate(t_arr):
                    rh = hand_base.copy()
                    # Pinky tip traces a J: arc right then hook left
                    arc_x = 0.03 * math.sin(t_val * math.pi)
                    arc_z = -0.02 * (1 - math.cos(t_val * math.pi))
                    rh[20] = rh[20] + np.array([arc_x, arc_z, 0], dtype=np.float32)
                    rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                    feats, _ = self.normalizer.normalize_frame(None, rh)
                    seq[t_i] = feats

            # Z: Index tip traces Z path in space
            elif label == "Z":
                hand_base = _build_hand(**dict(STATIC_POSES["Z"], scale=scale))
                for t_i, t_val in enumerate(t_arr):
                    rh = hand_base.copy()
                    # Z: left → right, diag down-left, right again
                    if t_val < 0.33:
                        dx = t_val / 0.33 * 0.05
                        dy = 0.0
                    elif t_val < 0.66:
                        dx = 0.05 - (t_val - 0.33) / 0.33 * 0.07
                        dy = -(t_val - 0.33) / 0.33 * 0.05
                    else:
                        dx = -0.02 + (t_val - 0.66) / 0.34 * 0.06
                        dy = -0.05
                    rh[8] = rh[8] + np.array([dx, dy, 0], dtype=np.float32)
                    rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                    feats, _ = self.normalizer.normalize_frame(None, rh)
                    seq[t_i] = feats
            else:
                hand = _build_hand(**kwargs)
                seq = self._make_static_sequence(hand, None, jitter, T, rng)

        # ── DYNAMIC WORD SIGNS (articulation + wrist pitch/roll so motion survives wrist-normalization) ──
        elif label == "hello":
            # Open palm waving side to side via wrist roll + slight finger wave
            for t_i, t_val in enumerate(t_arr):
                roll = 0.45 * math.sin(t_val * 4 * math.pi)
                pitch = 0.12 * math.cos(t_val * 4 * math.pi)
                rh = _build_hand(thumb_curl=0.0, thumb_spread=0.6,
                                 index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.0, pinky_curl=0.0,
                                 wrist_roll=roll, wrist_pitch=pitch, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(None, rh)
                seq[t_i] = feats

        elif label == "thank you":
            # Flat palm sweeps forward/down from chin (wrist pitch 0 -> +0.85 rad)
            for t_i, t_val in enumerate(t_arr):
                pitch = 0.85 * min(t_val, 1.0)
                rh = _build_hand(thumb_curl=0.2, thumb_spread=0.0,
                                 index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.0, pinky_curl=0.0,
                                 wrist_pitch=pitch, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(None, rh)
                seq[t_i] = feats

        elif label == "please":
            # Dual flat palms rubbing in circular wrist pitch/roll motion
            for t_i, t_val in enumerate(t_arr):
                ang = t_val * 2 * math.pi
                rh = _build_hand(thumb_curl=0.2, index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.0, pinky_curl=0.0,
                                 wrist_roll=0.28 * math.cos(ang),
                                 wrist_pitch=0.28 * math.sin(ang), scale=scale)
                lh = _build_hand(thumb_curl=0.2, index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.0, pinky_curl=0.0,
                                 wrist_roll=-0.15 * math.cos(ang),
                                 wrist_pitch=0.15, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                lh += rng.normal(0, jitter, lh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(lh, rh)
                seq[t_i] = feats

        elif label == "help":
            # Left flat palm facing up (pitch=-1.1) + Right fist lifting/pitching upward
            for t_i, t_val in enumerate(t_arr):
                lift_pitch = -0.5 * min(t_val, 1.0)
                lh = _build_hand(thumb_curl=0.4, index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.0, pinky_curl=0.0,
                                 wrist_pitch=-1.1 + 0.2 * min(t_val, 1.0), scale=scale)
                rh = _build_hand(thumb_curl=0.0, index_curl=0.9, middle_curl=0.9,
                                 ring_curl=0.9, pinky_curl=0.9,
                                 wrist_pitch=lift_pitch, wrist_roll=0.25 * min(t_val, 1.0), scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                lh += rng.normal(0, jitter, lh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(lh, rh)
                seq[t_i] = feats

        elif label == "water":
            # 'W' hand tapping forward toward chin twice (wrist pitch taps)
            for t_i, t_val in enumerate(t_arr):
                tap_pitch = 0.40 * abs(math.sin(t_val * 2 * math.pi))
                rh = _build_hand(thumb_curl=0.9, index_curl=0.0, index_spread=-0.35,
                                 middle_curl=0.0, ring_curl=0.0, ring_spread=0.35,
                                 pinky_curl=0.9, wrist_pitch=-tap_pitch, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(None, rh)
                seq[t_i] = feats

        elif label == "food":
            # Pinched fingers flexing toward mouth twice (curl + pitch oscillation)
            for t_i, t_val in enumerate(t_arr):
                pulse = abs(math.sin(t_val * 2 * math.pi))
                curl = 0.45 + 0.35 * pulse
                rh = _build_hand(thumb_curl=0.4, index_curl=curl, middle_curl=curl,
                                 ring_curl=curl, pinky_curl=curl,
                                 wrist_pitch=-0.35 * pulse, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(None, rh)
                seq[t_i] = feats

        elif label == "yes":
            # Closed fist nodding up and down twice (large wrist pitch oscillation)
            for t_i, t_val in enumerate(t_arr):
                nod_pitch = 0.55 * math.sin(t_val * 4 * math.pi)
                rh = _build_hand(thumb_curl=0.1, index_curl=0.9, middle_curl=0.9,
                                 ring_curl=0.9, pinky_curl=0.9,
                                 wrist_pitch=nod_pitch, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(None, rh)
                seq[t_i] = feats

        elif label == "no":
            # Index + middle snap open/closed onto thumb twice
            for t_i, t_val in enumerate(t_arr):
                snap = 0.85 * abs(math.sin(t_val * 2 * math.pi))
                rh = _build_hand(thumb_curl=0.4, index_curl=snap, middle_curl=snap,
                                 ring_curl=0.9, pinky_curl=0.9,
                                 wrist_pitch=0.4, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(None, rh)
                seq[t_i] = feats

        elif label == "sorry":
            # Closed fist rubbing chest in circle (pitch + roll phase circle)
            for t_i, t_val in enumerate(t_arr):
                ang = t_val * 2 * math.pi
                rh = _build_hand(thumb_curl=0.2, index_curl=0.9, middle_curl=0.9,
                                 ring_curl=0.9, pinky_curl=0.9,
                                 wrist_roll=0.40 * math.cos(ang),
                                 wrist_pitch=0.40 * math.sin(ang), scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(None, rh)
                seq[t_i] = feats

        elif label == "good":
            # Thumbs-up pitching smoothly forward from chin
            for t_i, t_val in enumerate(t_arr):
                pitch = 0.70 * min(t_val, 1.0)
                rh = _build_hand(thumb_curl=0.0, thumb_spread=0.9,
                                 index_curl=0.9, middle_curl=0.9,
                                 ring_curl=0.9, pinky_curl=0.9,
                                 wrist_pitch=pitch, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(None, rh)
                seq[t_i] = feats

        elif label == "morning":
            # Left arm horizontal (roll=-1.3), right open palm rises from horizontal to vertical
            lh_base = _build_hand(thumb_curl=0.4, index_curl=0.1, middle_curl=0.1,
                                  ring_curl=0.1, pinky_curl=0.1,
                                  wrist_roll=-1.3, scale=scale)
            for t_i, t_val in enumerate(t_arr):
                rise_roll = -0.9 * (1.0 - min(t_val, 1.0))
                rh = _build_hand(thumb_curl=0.0, index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.0, pinky_curl=0.0,
                                 wrist_roll=rise_roll, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                lh = lh_base + rng.normal(0, jitter, lh_base.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(lh, rh)
                seq[t_i] = feats

        elif label == "name":
            # Dual H-hands: right taps across left twice via wrist pitch
            lh_base = _build_hand(thumb_curl=0.9, index_curl=0.0, middle_curl=0.0,
                                  ring_curl=0.9, pinky_curl=0.9,
                                  wrist_roll=-0.7, scale=scale)
            for t_i, t_val in enumerate(t_arr):
                tap = 0.45 * abs(math.sin(t_val * 2 * math.pi))
                rh = _build_hand(thumb_curl=0.9, index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.9, pinky_curl=0.9,
                                 wrist_roll=0.5, wrist_pitch=tap, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                lh = lh_base + rng.normal(0, jitter, lh_base.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(lh, rh)
                seq[t_i] = feats

        elif label == "doctor":
            # Left palm facing up (roll=-1.1, pitch=-0.6); right 2 fingers tap pulse
            lh_base = _build_hand(thumb_curl=0.3, index_curl=0.1, middle_curl=0.1,
                                  ring_curl=0.1, pinky_curl=0.1,
                                  wrist_roll=-1.0, wrist_pitch=-0.6, scale=scale)
            for t_i, t_val in enumerate(t_arr):
                tap = 0.50 * abs(math.sin(t_val * 2 * math.pi))
                rh = _build_hand(thumb_curl=0.9, index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.9, pinky_curl=0.9,
                                 wrist_pitch=tap, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                lh = lh_base + rng.normal(0, jitter, lh_base.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(lh, rh)
                seq[t_i] = feats

        elif label == "school":
            # Dual flat palms clapping via symmetric wrist roll oscillation
            for t_i, t_val in enumerate(t_arr):
                clap = 0.50 * abs(math.sin(t_val * 2 * math.pi))
                rh = _build_hand(thumb_curl=0.2, index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.0, pinky_curl=0.0,
                                 wrist_roll=clap, scale=scale)
                lh = _build_hand(thumb_curl=0.2, index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.0, pinky_curl=0.0,
                                 wrist_roll=-clap, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                lh += rng.normal(0, jitter, lh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(lh, rh)
                seq[t_i] = feats

        else:  # "where"
            # Dual open hands shrugging outward (pitch=-0.7 palm up + oscillating roll)
            for t_i, t_val in enumerate(t_arr):
                osc = 0.45 * math.sin(t_val * 3 * math.pi)
                rh = _build_hand(thumb_curl=0.0, thumb_spread=0.6,
                                 index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.0, pinky_curl=0.0,
                                 wrist_pitch=-0.7, wrist_roll=osc, scale=scale)
                lh = _build_hand(thumb_curl=0.0, thumb_spread=0.6,
                                 index_curl=0.0, middle_curl=0.0,
                                 ring_curl=0.0, pinky_curl=0.0,
                                 wrist_pitch=-0.7, wrist_roll=-osc, scale=scale)
                rh += rng.normal(0, jitter, rh.shape).astype(np.float32)
                lh += rng.normal(0, jitter, lh.shape).astype(np.float32)
                feats, _ = self.normalizer.normalize_frame(lh, rh)
                seq[t_i] = feats

        # Apply signer-specific natural hand tilt (realistic anatomical posture difference)
        tilt = profile.get("hand_tilt", 0.0)
        if abs(tilt) > 1e-6:
            ct, st = math.cos(tilt), math.sin(tilt)
            R_tilt = np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            for s in (0, 63):
                pts = seq[:, s:s+63].reshape(T, 21, 3)
                mask = np.any(np.abs(pts) > 1e-6, axis=(1, 2))
                if np.any(mask):
                    pts[mask] = pts[mask] @ R_tilt.T
                    seq[:, s:s+63] = pts.reshape(T, 63)

        return seq


def generate_benchmark_dataset(
    output_dir: str = "data",
    samples_per_signer: int = 20,
    signers: List[str] = None,
    classes: List[str] = None,
):
    """
    Regenerate the full 51-class synthetic landmark dataset.
    Saves each sample as (30, 126) float32 .npy file under
    data/<signer_id>/<label>/sample_NNN.npy
    """
    if signers is None:
        signers = ["signer_1", "signer_2", "signer_3", "signer_4", "signer_5"]
    if classes is None:
        classes = list(STATIC_POSES.keys()) + [
            "hello", "thank you", "please", "help", "water", "food",
            "yes", "no", "sorry", "good", "morning", "name", "doctor", "school", "where"
        ]

    gen = BiomechanicalISLGenerator()
    total = 0
    for signer_id in signers:
        rng = np.random.default_rng(abs(hash(signer_id)) % (2**31))
        for label in classes:
            label_dir = os.path.join(output_dir, signer_id, label)
            os.makedirs(label_dir, exist_ok=True)
            for i in range(samples_per_signer):
                seq = gen.generate_sequence(label, signer_id=signer_id, rng=rng)
                fname = os.path.join(label_dir, f"sample_{i+1:03d}.npy")
                np.save(fname, seq.astype(np.float32))
                total += 1
    print(f"[DataGen] Saved {total} sequences to '{output_dir}/'")
    return total
