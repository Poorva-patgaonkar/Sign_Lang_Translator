"""
Real-Time Multi-Signer Data Collector for Indian Sign Language (ISL).
Records 30-frame landmark sequences via webcam and saves .npy arrays organized
by signer_id, label, and environmental condition.
"""
import os
import sys
import time
import argparse
from datetime import datetime
import yaml
import cv2
import numpy as np

# Ensure root directory is on PYTHONPATH
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.mediapipe_utils.hand_detector import MediaPipeHandsDetector
from src.preprocessing.normalizer import LandmarkNormalizer
from src.preprocessing.sequence import SequenceProcessor


def load_config(config_path: str = "config.yaml") -> dict:
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def draw_hud_text(
    frame: np.ndarray,
    text: str,
    pos: tuple,
    font_scale: float = 0.7,
    color: tuple = (255, 255, 255),
    thickness: int = 2,
    bg_color: tuple = (30, 30, 30)
):
    """Draw text with a dark rounded rectangle background for maximum readability."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    pad = 6
    cv2.rectangle(
        frame,
        (x - pad, y - text_h - pad),
        (x + text_w + pad, y + baseline + pad),
        bg_color,
        -1
    )
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def collect_samples(
    signer_id: str,
    classes: list,
    samples_per_class: int = 15,
    sequence_length: int = 30,
    condition: str = "normal",
    camera_idx: int = 0,
    output_dir: str = "data"
):
    detector = MediaPipeHandsDetector(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    normalizer = LandmarkNormalizer()
    processor = SequenceProcessor(target_length=sequence_length)

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"Error: Unable to open webcam at index {camera_idx}.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\n==========================================")
    print(f"  ISL DATA COLLECTOR - Signer: {signer_id}")
    print(f"  Condition: {condition} | Samples/Class: {samples_per_class}")
    print("==========================================")
    print("Controls:")
    print("  'r' -> Start countdown & record sample")
    print("  's' -> Skip to next class")
    print("  'q' -> Quit collector")
    print("==========================================\n")

    for class_idx, label in enumerate(classes):
        label_dir = os.path.join(output_dir, signer_id, label)
        os.makedirs(label_dir, exist_ok=True)

        existing = len([f for f in os.listdir(label_dir) if f.endswith(".npy")])
        samples_recorded = existing

        while samples_recorded < samples_per_class:
            # Stage 1: Waiting for user to press 'r'
            ready = False
            while not ready:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)  # Selfie mirror view
                raw_landmarks, presence, results = detector.extract_landmarks(frame)
                annotated = detector.draw_landmarks(frame, results)

                # Draw UI instructions
                draw_hud_text(
                    annotated,
                    f"Sign: [{label.upper()}]  ({class_idx+1}/{len(classes)})",
                    (30, 45),
                    font_scale=0.9,
                    color=(0, 255, 255)
                )
                draw_hud_text(
                    annotated,
                    f"Sample: {samples_recorded + 1} / {samples_per_class} | Signer: {signer_id}",
                    (30, 85),
                    font_scale=0.7,
                    color=(200, 200, 200)
                )
                draw_hud_text(
                    annotated,
                    "Press 'r' to Record | 's' to Skip | 'q' to Quit",
                    (30, annotated.shape[0] - 30),
                    font_scale=0.7,
                    color=(0, 255, 0)
                )

                # Presence indicators
                left_col = (0, 255, 0) if presence[0] > 0.5 else (0, 0, 255)
                right_col = (0, 255, 0) if presence[1] > 0.5 else (0, 0, 255)
                draw_hud_text(annotated, f"Left Hand: {'OK' if presence[0]>0.5 else 'None'}", (annotated.shape[1] - 220, 45), 0.6, left_col)
                draw_hud_text(annotated, f"Right Hand: {'OK' if presence[1]>0.5 else 'None'}", (annotated.shape[1] - 220, 85), 0.6, right_col)

                cv2.imshow("ISL Data Collector", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('r'):
                    ready = True
                elif key == ord('s'):
                    print(f"Skipping class {label}...")
                    samples_recorded = samples_per_class
                    ready = False
                    break
                elif key == ord('q'):
                    print("Exiting data collector...")
                    cap.release()
                    cv2.destroyAllWindows()
                    detector.close()
                    return

            if not ready:
                break

            # Stage 2: 3-second countdown
            countdown_seconds = 3
            start_countdown = time.time()
            while time.time() - start_countdown < countdown_seconds:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                raw_landmarks, _, results = detector.extract_landmarks(frame)
                annotated = detector.draw_landmarks(frame, results)

                elapsed = time.time() - start_countdown
                remaining = int(countdown_seconds - elapsed) + 1

                # Prominent countdown in center of screen
                h, w, _ = annotated.shape
                cv2.putText(
                    annotated,
                    f"GET READY: {remaining}",
                    (w // 2 - 180, h // 2),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1.6,
                    (0, 255, 255),
                    3,
                    cv2.LINE_AA
                )
                draw_hud_text(annotated, f"Target: [{label.upper()}]", (w // 2 - 100, h // 2 + 60), 0.9, (255, 255, 255))
                cv2.imshow("ISL Data Collector", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    detector.close()
                    return

            # Stage 3: Record exact 30 frames
            recorded_sequence = []
            print(f"Recording '{label}' sample {samples_recorded + 1}...")

            while len(recorded_sequence) < sequence_length:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                raw_landmarks, presence, results = detector.extract_landmarks(frame)
                annotated = detector.draw_landmarks(frame, results)

                # Store raw landmarks (126 features)
                recorded_sequence.append(raw_landmarks)

                # Visual progress bar
                progress_pct = len(recorded_sequence) / sequence_length
                h, w, _ = annotated.shape
                bar_w = int(w * 0.6)
                bar_x = int(w * 0.2)
                bar_y = h - 60
                cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_w, bar_y + 20), (50, 50, 50), -1)
                cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + int(bar_w * progress_pct), bar_y + 20), (0, 0, 255), -1)

                draw_hud_text(
                    annotated,
                    f"RECORDING! Frame {len(recorded_sequence)}/{sequence_length}",
                    (bar_x, bar_y - 12),
                    0.7,
                    (0, 0, 255)
                )

                cv2.imshow("ISL Data Collector", annotated)
                cv2.waitKey(1)

            # Stage 4: Process & save .npy file
            seq_array = np.array(recorded_sequence, dtype=np.float32)
            # Standardize and normalize
            seq_array = processor.process(seq_array)
            norm_seq = normalizer.normalize_sequence(seq_array)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{condition}_{timestamp}_{samples_recorded + 1:03d}.npy"
            filepath = os.path.join(label_dir, filename)
            np.save(filepath, norm_seq)

            samples_recorded += 1
            print(f" Saved: {filepath} (Shape: {norm_seq.shape})")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("\n Collection session completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time Indian Sign Language Landmark Collector")
    parser.add_argument("--signer_id", type=str, default="signer_1", help="Identifier for current signer (e.g. signer_1)")
    parser.add_argument("--condition", type=str, default="normal", help="Condition: normal, dim_light, cluttered_bg, angle_offset")
    parser.add_argument("--samples_per_class", type=int, default=15, help="Number of sequences per class")
    parser.add_argument("--sequence_length", type=int, default=30, help="Frames per sequence")
    parser.add_argument("--camera_idx", type=int, default=0, help="Webcam device index")
    parser.add_argument("--output_dir", type=str, default="data", help="Root data directory")
    args = parser.parse_args()

    cfg = load_config()
    vocab = (
        cfg.get("vocabulary", {}).get("static_alphabets", []) +
        cfg.get("vocabulary", {}).get("static_digits", []) +
        cfg.get("vocabulary", {}).get("dynamic_words", [])
    )
    if not vocab:
        vocab = ["A", "B", "C", "hello", "thank you", "please", "help"]

    collect_samples(
        signer_id=args.signer_id,
        classes=vocab,
        samples_per_class=args.samples_per_class,
        sequence_length=args.sequence_length,
        condition=args.condition,
        camera_idx=args.camera_idx,
        output_dir=args.output_dir
    )
