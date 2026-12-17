"""
Unit tests for preprocessing, normalization, sequence processing, and augmentation.
"""
import numpy as np
import pytest
from src.preprocessing.normalizer import LandmarkNormalizer
from src.preprocessing.sequence import SequenceProcessor, RollingSequenceBuffer
from src.data.augment import LandmarkAugmentor


def test_wrist_normalization():
    normalizer = LandmarkNormalizer()
    # Random hand of shape (21, 3)
    np.random.seed(42)
    hand = np.random.uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)
    norm_hand, present = normalizer.normalize_single_hand(hand)

    assert present is True
    # Wrist is landmark index 0: should be [0.0, 0.0, 0.0]
    np.testing.assert_allclose(norm_hand[0], [0.0, 0.0, 0.0], atol=1e-6)
    # Maximum distance from wrist should be 1.0 (scale invariance)
    max_dist = np.max(np.linalg.norm(norm_hand, axis=1))
    np.testing.assert_allclose(max_dist, 1.0, atol=1e-6)


def test_scale_invariance():
    normalizer = LandmarkNormalizer()
    np.random.seed(42)
    base_hand = np.random.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)

    norm_base, _ = normalizer.normalize_single_hand(base_hand)
    norm_scaled_2x, _ = normalizer.normalize_single_hand(base_hand * 2.5)
    norm_scaled_half, _ = normalizer.normalize_single_hand(base_hand * 0.4)

    np.testing.assert_allclose(norm_base, norm_scaled_2x, atol=1e-5)
    np.testing.assert_allclose(norm_base, norm_scaled_half, atol=1e-5)


def test_translation_invariance():
    normalizer = LandmarkNormalizer()
    np.random.seed(42)
    base_hand = np.random.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)

    offset = np.array([15.2, -8.7, 4.3], dtype=np.float32)
    shifted_hand = base_hand + offset

    norm_base, _ = normalizer.normalize_single_hand(base_hand)
    norm_shifted, _ = normalizer.normalize_single_hand(shifted_hand)

    np.testing.assert_allclose(norm_base, norm_shifted, atol=1e-5)


def test_sequence_missing_gap_interpolation():
    processor = SequenceProcessor(target_length=30, max_interpolation_gap=4)
    # Create 30 frames with constant right hand values
    seq = np.zeros((30, 126), dtype=np.float32)
    # Let right hand (63:126) have constant position 1.0 at frame 5 and 2.0 at frame 9
    seq[5, 63:] = 1.0
    seq[9, 63:] = 2.0
    # Frames 6, 7, 8 are all 0.0 (missed detections, gap = 3 frames)

    interpolated = processor.interpolate_missing_detections(seq)

    # Frame 7 (midpoint) should be approximately 1.5
    np.testing.assert_allclose(interpolated[7, 63:], 1.5, atol=1e-5)
    # Frame 6 should be 1.25
    np.testing.assert_allclose(interpolated[6, 63:], 1.25, atol=1e-5)
    # Frame 8 should be 1.75
    np.testing.assert_allclose(interpolated[8, 63:], 1.75, atol=1e-5)


def test_sequence_resampling():
    processor = SequenceProcessor(target_length=30)
    # Test shorter sequence (15 frames)
    short_seq = np.ones((15, 126), dtype=np.float32) * 5.0
    resampled_short = processor.standardize_length(short_seq)
    assert resampled_short.shape == (30, 126)
    np.testing.assert_allclose(resampled_short, 5.0, atol=1e-5)

    # Test longer sequence (45 frames)
    long_seq = np.linspace(0.0, 1.0, 45)[:, None] * np.ones((1, 126), dtype=np.float32)
    resampled_long = processor.standardize_length(long_seq)
    assert resampled_long.shape == (30, 126)
    np.testing.assert_allclose(resampled_long[0], 0.0, atol=1e-5)
    np.testing.assert_allclose(resampled_long[-1], 1.0, atol=1e-5)


def test_rolling_buffer():
    buf = RollingSequenceBuffer(buffer_size=30, feature_dim=126)
    assert buf.is_ready() is False
    assert buf.get_sequence() is None

    # Push 29 frames
    for _ in range(29):
        buf.append(np.ones(126, dtype=np.float32))
    assert buf.is_ready() is False

    # Push 30th frame
    buf.append(np.ones(126, dtype=np.float32) * 2.0)
    assert buf.is_ready() is True
    seq = buf.get_sequence()
    assert seq is not None
    assert seq.shape == (30, 126)
    assert seq[-1, 0] == 2.0

    # Push 31st frame (FIFO behavior)
    buf.append(np.ones(126, dtype=np.float32) * 3.0)
    seq = buf.get_sequence()
    assert seq.shape == (30, 126)
    assert seq[-1, 0] == 3.0
    assert seq[-2, 0] == 2.0


def test_augmentations():
    augmentor = LandmarkAugmentor(seed=42)
    seq = np.ones((30, 126), dtype=np.float32) * 0.5
    augmented = augmentor.augment(seq)

    assert augmented.shape == (30, 126)
    assert not np.isnan(augmented).any()
    assert not np.isinf(augmented).any()
    # Check that rotation and jitter actually changed the values
    assert not np.allclose(seq, augmented)
