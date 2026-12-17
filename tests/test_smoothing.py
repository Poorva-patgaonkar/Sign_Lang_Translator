"""
Unit tests for Temporal Smoothing, Confidence Gating, Debounce, and 'No Hand = No Prediction'.
"""
import time
import pytest
from src.sentence_builder.builder import SentenceBuilder


def test_no_hand_no_prediction():
    """Rule 5: No hand detected must yield 'No Hand' and emit zero predictions/words."""
    builder = SentenceBuilder(confidence_threshold=0.70)

    # When no hands are detected
    for _ in range(10):
        res = builder.update(raw_prediction="F", confidence=0.95, hands_detected=False)
        assert res["display_label"] == "No Hand"
        assert res["is_confident"] is False
        assert res["new_word"] is None

    assert builder.get_sentence() == ""


def test_confidence_threshold_gating():
    """Rule 3: Predictions below threshold output 'Please repeat' and are never confirmed."""
    builder = SentenceBuilder(confidence_threshold=0.75)

    # Feed frames with confidence 0.60 (below threshold)
    for _ in range(15):
        res = builder.update(raw_prediction="A", confidence=0.60, hands_detected=True)
        assert res["display_label"] == "Please repeat"
        assert res["is_confident"] is False
        assert res["new_word"] is None

    assert builder.get_sentence() == ""


def test_debounce_prevents_runaway_repeats():
    """Rule 4: Holding the same sign must NOT output 'FFFFFF' repeatedly."""
    builder = SentenceBuilder(
        confidence_threshold=0.70,
        smoothing_window=3,
        min_consecutive_detections=3,
        debounce_seconds=1.5
    )

    # Initial confirmation of 'F'
    res = None
    for _ in range(3):
        res = builder.update(raw_prediction="F", confidence=0.90, hands_detected=True)
    assert res["new_word"] == "F"
    assert builder.get_sentence() == "F"

    # Next 20 frames continue holding 'F' continuously within <1.5s
    # None of these should append another 'F'
    for _ in range(20):
        res = builder.update(raw_prediction="F", confidence=0.90, hands_detected=True)
        assert res["new_word"] is None

    # Sentence must still be strictly single 'F', NOT 'FFFFF'
    assert builder.get_sentence() == "F"


def test_debounce_trigger_a_different_sign():
    """Rule 4 Trigger A: A different sign confirms and appends immediately once held."""
    builder = SentenceBuilder(
        confidence_threshold=0.70,
        smoothing_window=3,
        min_consecutive_detections=3,
        debounce_seconds=1.5
    )

    # Confirm 'A'
    for _ in range(3):
        builder.update("A", 0.90, hands_detected=True)
    assert builder.get_sentence() == "A"

    # Now transition to different sign 'B'
    appended = []
    for _ in range(5):
        r = builder.update("B", 0.90, hands_detected=True)
        if r["new_word"] is not None:
            appended.append(r["new_word"])
    assert appended == ["B"]
    assert builder.get_sentence() == "AB"


def test_debounce_trigger_b_hand_left_and_returned():
    """Rule 4 Trigger B: Hand leaves frame (>=5 frames) and returns allows re-appending same sign."""
    builder = SentenceBuilder(
        confidence_threshold=0.70,
        smoothing_window=3,
        min_consecutive_detections=3,
        debounce_seconds=10.0  # Set long cooldown so trigger B is specifically verified
    )

    # 1. Confirm 'F'
    for _ in range(3):
        builder.update("F", 0.90, hands_detected=True)
    assert builder.get_sentence() == "F"

    # 2. Hand leaves frame for 6 frames
    for _ in range(6):
        builder.update(None, 0.0, hands_detected=False)

    # 3. Hand returns with 'F' again
    for _ in range(3):
        res = builder.update("F", 0.90, hands_detected=True)
    assert res["new_word"] == "F"
    assert builder.get_sentence() == "FF"


def test_debounce_trigger_c_hold_cooldown_passed():
    """Rule 4 Trigger C: Holding the same sign for >= cooldown seconds allows re-appending."""
    builder = SentenceBuilder(
        confidence_threshold=0.70,
        smoothing_window=3,
        min_consecutive_detections=3,
        debounce_seconds=0.1  # Fast 100ms cooldown for test
    )

    # Confirm 'F'
    for _ in range(3):
        builder.update("F", 0.90, hands_detected=True)
    assert builder.get_sentence() == "F"

    # Wait for cooldown to expire
    time.sleep(0.12)

    # Now holding 'F' for 3 more frames re-appends 'F'
    for _ in range(3):
        res = builder.update("F", 0.90, hands_detected=True)
    assert res["new_word"] == "F"
    assert builder.get_sentence() == "FF"


def test_sentence_controls():
    """Test backspace and clear controls."""
    builder = SentenceBuilder(
        confidence_threshold=0.70,
        smoothing_window=2,
        min_consecutive_detections=2
    )

    for char in ["H", "I"]:
        for _ in range(4):
            builder.update(char, 0.90, hands_detected=True)

    assert builder.get_sentence() == "HI"

    builder.backspace()
    assert builder.get_sentence() == "H"

    builder.clear()
    assert builder.get_sentence() == ""


def test_natural_sentence_and_pause_to_speak():
    """Verify natural sentence formatting and automatic completed_sentence trigger on pause."""
    builder = SentenceBuilder(
        confidence_threshold=0.70,
        smoothing_window=2,
        min_consecutive_detections=2,
        no_hand_boundary_frames=5,
        sentence_pause_frames=10,
    )

    for word in ["please", "water"]:
        for _ in range(3):
            builder.update(word, 0.90, hands_detected=True)

    assert builder.get_sentence() == "please water"
    assert builder.get_spoken_sentence() == "Can I have some water, please?"

    # Lower hands until sentence_pause_frames triggers once
    completed = []
    for _ in range(15):
        res = builder.update(None, 0.0, hands_detected=False)
        if res.get("completed_sentence"):
            completed.append(res["completed_sentence"])

    assert completed == ["Can I have some water, please?"]


def test_multiword_sentence_patterns():
    """Verify 2-word and 3-word sentence mappings."""
    cases = [
        (["good", "morning"], "Good morning!"),
        (["please", "help", "doctor"], "Please help, I need a doctor!"),
        (["no", "thank you"], "No, thank you."),
        (["hello", "where", "school"], "Hello, where is the school?"),
        (["hello", "name", "A", "B"], "Hello, my name is AB."),
    ]
    for tokens, expected in cases:
        b = SentenceBuilder(confidence_threshold=0.7, smoothing_window=2, min_consecutive_detections=2)
        for tok in tokens:
            for _ in range(3):
                b.update(tok, 0.9, hands_detected=True)
        assert b.get_spoken_sentence() == expected
