"""
Interactive Real Data Collector for Indian Sign Language (ISL).
Captures real-world webcam dual-hand landmark sequences with canonical normalization.
"""
import os
import sys
import time
import argparse
import yaml
import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.mediapipe_utils.hand_detector import MediaPipeHandsDetector
from src.preprocessing.normalizer import LandmarkNormalizer
from src.preprocessing.sequence import SequenceProcessor


def collect_real_data(
    signer_id: str = "real_signer_1",
    target_classes: list = None,
    samples_per_class: int = 5,
    camera_idx: int = 0,
    output_dir: str = "data"
):
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if target_classes is None:
        target_classes = cfg["vocabulary"]["static_alphabets"][:5] + cfg["vocabulary"]["dynamic_words"][:3]

    detector = MediaPipeHandsDetector(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    normalizer = LandmarkNormalizer()
    processor = SequenceProcessor(target_length=30)

    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"[Error] Cannot open webcam index {camera_idx}.")
        return

    print("==================================================")
    print(f"  REAL ISL DATA COLLECTOR: {signer_id}")
    print(f"  Classes ({len(target_classes)}): {target_classes}")
    print(f"  Samples per class: {samples_per_class}")
    print("==================================================")
    print("Controls: 'r' to start countdown, 's' to skip, 'q' to quit\n")

    for c_idx, label in enumerate(target_classes):
        label_dir = os.path.join(output_dir, signer_id, label)
        os.makedirs(label_dir, exist_ok=True)

        for s_idx in range(samples_per_class):
            print(f"\nTarget Sign: [{label.upper()}] | Sample {s_idx+1}/{samples_per_class}")
            print("Position your hands and press 'r' to start countdown...")

            # Standby mode
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                raw_feats, presence, results = detector.extract_landmarks(frame)
                annotated = detector.draw_landmarks(frame, results)

                h, w, _ = annotated.shape
                cv2.putText(annotated, f"TARGET: {label.upper()} ({s_idx+1}/{samples_per_class})", (30, 45),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 255, 255), 2)
                cv2.putText(annotated, "Press 'r' to Record | 's' to Skip | 'q' to Quit", (30, h - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                cv2.imshow("Real Data Collector", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('r'):
                    break
                elif key == ord('s'):
                    print(f"Skipping {label}...")
                    break
                elif key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    detector.close()
                    return

            if key == ord('s'):
                break

            # 3-second countdown
            t_start = time.time()
            while time.time() - t_start < 2.5:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                raw_feats, presence, results = detector.extract_landmarks(frame)
                annotated = detector.draw_landmarks(frame, results)

                sec = int(2.5 - (time.time() - t_start)) + 1
                cv2.putText(annotated, f"RECORDING IN: {sec}", (w//2 - 140, h//2),
                            cv2.FONT_HERSHEY_DUPLEX, 1.3, (0, 165, 255), 3)
                cv2.imshow("Real Data Collector", annotated)
                cv2.waitKey(1)

            # Record 30 frames
            recorded_frames = []
            while len(recorded_frames) < 30:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                raw_feats, presence, results = detector.extract_landmarks(frame)
                annotated = detector.draw_landmarks(frame, results)

                # Canonicalize single hand
                left_raw = raw_feats[:63].reshape(21, 3)
                right_raw = raw_feats[63:].reshape(21, 3)
                if presence[0] > 0.5 and presence[1] < 0.5:
                    mirrored_left = left_raw.copy()
                    mirrored_left[:, 0] = -mirrored_left[:, 0]
                    norm_frame, _ = normalizer.normalize_frame(None, mirrored_left)
                elif presence[1] > 0.5 and presence[0] < 0.5:
                    norm_frame, _ = normalizer.normalize_frame(None, right_raw)
                else:
                    norm_frame, _ = normalizer.normalize_frame(left_raw, right_raw)

                recorded_frames.append(norm_frame)

                cv2.putText(annotated, f"RECORDING: {len(recorded_frames)}/30", (30, 45),
                            cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 0, 255), 2)
                cv2.imshow("Real Data Collector", annotated)
                cv2.waitKey(1)

            seq_arr = np.array(recorded_frames, dtype=np.float32)
            seq_processed = processor.process(seq_arr)
            filename = f"real_sample_{s_idx+1:03d}.npy"
            save_path = os.path.join(label_dir, filename)
            np.save(save_path, seq_processed)
            print(f" Saved: {save_path}")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("\n[Done] All real samples collected successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--signer", type=str, default="real_signer_1")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    collect_real_data(signer_id=args.signer, samples_per_class=args.samples, camera_idx=args.camera)
