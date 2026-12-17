"""
Real-Time Indian Sign Language to Text System ("Sign Language Translator").
Webcam -> MediaPipe dual-hand landmarks -> CNN-LSTM (ONNX) ->
Confidence Gating -> Temporal Smoothing -> Sentence Builder -> High-Contrast HUD (+ Speech).

Modes:
  - custom5 (default): Focused 5-class detector (2 sentences: "Hello, how are you?",
    "May I help you?" + 3 words: "hello", "help", "thank you").
  - sentences15: 15 dynamic word signs from the full 51-class model.
  - all51: All 51 classes (26 letters + 10 digits + 15 dynamic words).
"""
import os
import sys
import time
import json
import argparse
import yaml
import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.mediapipe_utils.hand_detector import MediaPipeHandsDetector
from src.preprocessing.normalizer import LandmarkNormalizer
from src.preprocessing.sequence import RollingSequenceBuffer
from src.sentence_builder.builder import SentenceBuilder
from src.tts.speaker import AsyncTTSEngine


def draw_styled_rect(img, pt1, pt2, color, thickness=1, radius=6):
    """Draw a rectangle on the frame."""
    cv2.rectangle(img, pt1, pt2, color, thickness)


def draw_hud_box(frame, x, y, w, h, bg_color=(25, 25, 25), alpha=0.75):
    """Draw semi-transparent dark rounded HUD panel."""
    sub_img = frame[y:y+h, x:x+w]
    if sub_img.shape[0] == 0 or sub_img.shape[1] == 0:
        return
    bg_rect = np.full_like(sub_img, bg_color, dtype=np.uint8)
    cv2.addWeighted(bg_rect, alpha, sub_img, 1.0 - alpha, 0, sub_img)
    frame[y:y+h, x:x+w] = sub_img
    cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 60, 60), 1)


class ISLTranslatorApp:
    MODES = ("custom5", "sentences15", "all51")

    def __init__(self, config_path: str = "config.yaml", mode: str = "custom5"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.models_dir = self.cfg["paths"]["models_dir"]
        self.custom5_dir = os.path.join(self.models_dir, "custom_5")

        # 1. Models & Preprocessing
        self.detector = MediaPipeHandsDetector(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.normalizer = LandmarkNormalizer()
        self.sequence_buffer = RollingSequenceBuffer(buffer_size=30, feature_dim=126)

        # 2. Load requested mode (falls back to sentences15 if custom_5 missing)
        if mode == "custom5" and not os.path.exists(os.path.join(self.custom5_dir, "sign_language_model.onnx")):
            print("[Warning] models/custom_5 not found. Falling back to 'sentences15' mode.")
            mode = "sentences15"

        self.mode = mode
        self._load_mode_engine(self.mode)

        # 3. Sentence Builder & Confidence Gating
        inf_cfg = self.cfg.get("inference", {})
        self.confidence_threshold = 0.50 if self.mode == "custom5" else 0.35
        self.sentence_builder = SentenceBuilder(
            confidence_threshold=self.confidence_threshold,
            smoothing_window=inf_cfg.get("smoothing_window", 4),
            min_consecutive_detections=3,
            debounce_seconds=1.5,
            no_hand_boundary_frames=8,
            sentence_pause_frames=14,
            uncertain_message="Please repeat"
        )

        # 4. Decoupled Non-Blocking TTS (enabled by default)
        self.tts = AsyncTTSEngine(
            enabled=self.cfg.get("tts", {}).get("enabled", True),
            speech_rate=self.cfg.get("tts", {}).get("rate", 150)
        )

        # Inference cadence & profiling
        self.frame_idx = 0
        self.inference_stride = 2  # Run inference every 2 frames
        self.last_pred_label = "Waiting..."
        self.last_confidence = 0.0
        self.last_latency_ms = 0.0
        self.missed_hand_count = 0
        self.last_softmax_probs = None
        self.last_printed_time = 0.0

        # FPS calculation
        self.prev_time = time.time()
        self.fps = 30.0

    def _load_mode_engine(self, mode: str):
        """Load the appropriate ONNX model and label map for the active mode."""
        self.mode = mode
        self.sentence_only = (mode == "sentences15")

        if mode == "custom5":
            label_map_path = os.path.join(self.custom5_dir, "label_map.json")
            chosen_model = os.path.join(self.custom5_dir, "sign_language_model.onnx")
        else:
            label_map_path = os.path.join(self.models_dir, "label_map.json")
            quant_model_path = os.path.join(self.models_dir, "sign_language_model_quantized.onnx")
            onnx_model_path = os.path.join(self.models_dir, "sign_language_model.onnx")
            chosen_model = onnx_model_path if os.path.exists(onnx_model_path) else quant_model_path

        with open(label_map_path, "r", encoding="utf-8") as f:
            lmap = json.load(f)
            self.idx_to_label = {int(k): v for k, v in lmap["idx_to_label"].items()}
            self.label_to_idx = lmap["label_to_idx"]

        word_set = set(self.cfg.get("vocabulary", {}).get("dynamic_words", []))
        self.non_word_indices = (
            [idx for idx, lbl in self.idx_to_label.items() if lbl not in word_set]
            if self.sentence_only else []
        )

        print(f"[Engine] Mode='{mode}' | Model='{chosen_model}' | Classes={list(self.label_to_idx.keys())}")
        self.ort_session = ort.InferenceSession(chosen_model, providers=["CPUExecutionProvider"])
        self.input_name = self.ort_session.get_inputs()[0].name

    def process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        self.frame_idx += 1

        # Calculate FPS
        now = time.time()
        dt = now - self.prev_time
        self.prev_time = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

        # 1. MediaPipe landmark detection
        raw_feats, presence, results = self.detector.extract_landmarks(frame_bgr)
        left_detected = bool(presence[0] > 0.5)
        right_detected = bool(presence[1] > 0.5)
        hands_detected = left_detected or right_detected

        # -------------------------------------------------------------
        # 2. FLICKER TOLERANCE & NO-HAND GATING
        # -------------------------------------------------------------
        if not hands_detected:
            self.missed_hand_count += 1
            # Only declare hand gone if missed for >= 8 consecutive frames (~0.3s)
            if self.missed_hand_count >= 8:
                self.sequence_buffer.clear()
                self.last_pred_label = None
                self.last_confidence = 0.0
                self.last_softmax_probs = None

                builder_result = self.sentence_builder.update(
                    raw_prediction=None,
                    confidence=0.0,
                    hands_detected=False
                )
                completed_sentence = builder_result.get("completed_sentence")
                if completed_sentence:
                    print(f"[Voice Sentence] {completed_sentence}")
                    if self.tts.is_enabled():
                        self.tts.speak(completed_sentence)

                annotated = self.detector.draw_landmarks(frame_bgr, results)
                self._render_hud(annotated, builder_result)
                return annotated
            else:
                # Tolerating momentary tracker jitter: hold last valid frame
                if len(self.sequence_buffer.buffer) > 0:
                    norm_frame = self.sequence_buffer.buffer[-1]
                    self.sequence_buffer.append(norm_frame)
        else:
            self.missed_hand_count = 0

            # -------------------------------------------------------------
            # 3. HANDEDNESS CANONICALIZATION & BUFFERING
            # -------------------------------------------------------------
            left_raw = raw_feats[:63].reshape(21, 3)
            right_raw = raw_feats[63:].reshape(21, 3)

            # Route single-hand signs into canonical active slot (right hand 63:126)
            if left_detected and not right_detected:
                mirrored_left = left_raw.copy()
                mirrored_left[:, 0] = -mirrored_left[:, 0]  # Mirror X so Left matches canonical Right anatomy
                norm_frame, _ = self.normalizer.normalize_frame(None, mirrored_left)
            elif right_detected and not left_detected:
                norm_frame, _ = self.normalizer.normalize_frame(None, right_raw)
            else:
                norm_frame, _ = self.normalizer.normalize_frame(left_raw, right_raw)

            self.sequence_buffer.append(norm_frame)

        # -------------------------------------------------------------
        # 4. PERIODIC INFERENCE
        # -------------------------------------------------------------
        min_buf = 8 if self.mode in ("custom5", "sentences15") else 3
        if self.sequence_buffer.is_ready(min_frames=min_buf) and (self.frame_idx % self.inference_stride == 0):
            seq = self.sequence_buffer.get_sequence()
            if seq is not None:
                t_inf_start = time.perf_counter()
                inp = np.expand_dims(seq, axis=0)
                logits = self.ort_session.run(None, {self.input_name: inp})[0]
                if self.sentence_only and self.non_word_indices:
                    logits = logits.copy()
                    logits[:, self.non_word_indices] = -1e9
                exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
                probs = (exp_logits / np.sum(exp_logits, axis=-1, keepdims=True))[0]
                self.last_softmax_probs = probs

                pred_idx = int(np.argmax(probs))
                self.last_confidence = float(probs[pred_idx])
                self.last_pred_label = self.idx_to_label.get(pred_idx, "Unknown")
                self.last_latency_ms = (time.perf_counter() - t_inf_start) * 1000

                # Print live recognized sign and top-3 classes to terminal
                if (now - self.last_printed_time) >= 0.8:
                    top3_idx = np.argsort(probs)[::-1][:3]
                    top3_str = ", ".join([f"{self.idx_to_label[i]}: {probs[i]*100:.1f}%" for i in top3_idx])
                    print(f"[Live Recognized] Sign: {self.last_pred_label:<20s} (Conf: {self.last_confidence*100:4.1f}%) | Top 3: [{top3_str}]")
                    self.last_printed_time = now

        # -------------------------------------------------------------
        # 5. UPDATE SENTENCE BUILDER STATE WITH DEBOUNCE
        # -------------------------------------------------------------
        builder_result = self.sentence_builder.update(
            raw_prediction=self.last_pred_label if (self.last_pred_label and self.missed_hand_count < 8) else None,
            confidence=self.last_confidence,
            hands_detected=(self.missed_hand_count < 8)
        )

        # 6. Speak & log newly confirmed sign immediately in custom5 mode
        new_word = builder_result.get("new_word")
        if new_word:
            print(f"[Detected] + '{new_word}' -> \"{builder_result.get('spoken_sentence', '')}\"")
            if self.mode == "custom5" and self.tts.is_enabled():
                self.tts.speak(new_word)
                # Prevent duplicate re-speaking when lowering hands immediately afterward
                self.sentence_builder.has_unspoken_sentence = False

        # 7. Draw annotations & HUD
        annotated = self.detector.draw_landmarks(frame_bgr, results)
        self._render_hud(annotated, builder_result)

        return annotated

    def _render_hud(self, frame: np.ndarray, builder_result: dict):
        h, w, _ = frame.shape

        # A. Top Header Panel (Recognition & Confidence)
        draw_hud_box(frame, 20, 15, w - 40, 85, bg_color=(20, 20, 20), alpha=0.85)

        display_label = builder_result.get("display_label", "Waiting...")
        is_confident = builder_result.get("is_confident", False)

        if display_label == "No Hand":
            main_text = "SIGN: NO HAND DETECTED"
            label_col = (140, 140, 140)
        elif is_confident:
            main_text = f"DETECTED: {display_label.upper()}  [CONFIRMED]"
            label_col = (0, 255, 0)
        elif self.last_pred_label:
            main_text = f"DETECTED: {self.last_pred_label.upper()}  [HOLDING...]"
            label_col = (0, 215, 255)
        else:
            main_text = "SIGN: WAITING FOR GESTURE..."
            label_col = (180, 180, 180)

        cv2.putText(frame, main_text, (35, 55), cv2.FONT_HERSHEY_DUPLEX, 0.80, label_col, 2, cv2.LINE_AA)

        # Confidence Bar
        conf_pct = min(max(self.last_confidence, 0.0), 1.0)
        bar_w = 200
        bar_x = w - bar_w - 50
        bar_y = 42
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 16), (60, 60, 60), -1)
        bar_fill = int(bar_w * conf_pct)
        bar_col = (0, 255, 0) if self.last_confidence >= self.confidence_threshold else (0, 140, 255)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_fill, bar_y + 16), bar_col, -1)
        cv2.putText(frame, f"Conf: {conf_pct*100:.1f}% (Thresh: {self.confidence_threshold:.2f})", (bar_x, bar_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)

        # Telemetry: FPS, Latency, Mode, and Speech
        cv2.putText(frame, f"FPS: {self.fps:.1f} | Latency: {self.last_latency_ms:.1f}ms", (35, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
        mode_labels = {"custom5": "CUSTOM 5", "sentences15": "15 WORDS", "all51": "ALL 51"}
        cv2.putText(frame, f"Mode [m]: {mode_labels.get(self.mode, self.mode)}", (w - 420, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1, cv2.LINE_AA)
        tts_status = "ON" if self.tts.is_enabled() else "OFF"
        cv2.putText(frame, f"Speech [t]: {tts_status}", (w - 200, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255) if tts_status=="ON" else (150, 150, 150), 1, cv2.LINE_AA)

        # B. Bottom Sentence Panel
        draw_hud_box(frame, 20, h - 120, w - 40, 105, bg_color=(15, 15, 15), alpha=0.90)
        raw_gloss = builder_result.get("current_sentence", "")
        sentence = builder_result.get("spoken_sentence") or raw_gloss
        if not sentence:
            if self.mode == "custom5":
                sentence = "[Sign: hello | help | thank you | Hello, how are you? | May I help you?]"
                font_scale = 0.65
            else:
                sentence = "[Perform signs to compose a full sentence...]"
                font_scale = 0.85
            sent_col = (150, 150, 150)
        else:
            if len(sentence) > 60:
                sentence = "..." + sentence[-57:]
            font_scale = 0.85
            sent_col = (255, 255, 255)

        gloss_disp = f"GLOSS: {raw_gloss[-55:]}" if raw_gloss else "GLOSS: (none)"
        cv2.putText(frame, "TRANSLATED SENTENCE:", (35, h - 95), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, gloss_disp, (265, h - 95), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (170, 170, 170), 1, cv2.LINE_AA)
        cv2.putText(frame, sentence, (35, h - 56), cv2.FONT_HERSHEY_SIMPLEX, font_scale, sent_col, 2, cv2.LINE_AA)

        # Controls Hint
        hints = "[q] Quit | [SPACE] Speak | [c] Clear | [b] Backspace | [t] Voice | [m] Mode | [+]/[-] Thresh"
        cv2.putText(frame, hints, (35, h - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

    def run(self, camera_idx: int = 0):
        cap = cv2.VideoCapture(camera_idx)
        if not cap.isOpened():
            print(f"[Error] Could not access webcam device {camera_idx}.")
            print("Falling back to headless automated self-test verification...")
            self.run_headless_verification(num_frames=60)
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("\n==========================================")
        print("  SIGN LANGUAGE TRANSLATOR - LIVE RUNTIME")
        print("==========================================")
        print(f"Active Classes ({len(self.label_to_idx)}): {list(self.label_to_idx.keys())}")
        print("Controls:")
        print("  'q'     -> Quit application")
        print("  'SPACE' -> Speak current sentence now")
        print("  'c'     -> Clear running sentence")
        print("  'b'     -> Backspace (delete last word)")
        print("  't'     -> Toggle Text-to-Speech (currently " + ("ON" if self.tts.is_enabled() else "OFF") + ")")
        print("  'm'     -> Cycle Mode: custom5 -> sentences15 -> all51")
        print("  '+'     -> Increase confidence threshold")
        print("  '-'     -> Decrease confidence threshold")
        print("==========================================\n")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Warning] Frame capture interrupted.")
                break

            frame = cv2.flip(frame, 1)  # Mirror for natural signing
            annotated = self.process_frame(frame)

            cv2.imshow("Indian Sign Language Translator (ISL)", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key in [ord(' '), 13]:
                spoken = self.sentence_builder.get_spoken_sentence()
                if spoken:
                    print(f"[Voice Sentence] {spoken}")
                    self.tts.speak(spoken, force=True)
            elif key == ord('c'):
                self.sentence_builder.clear()
            elif key == ord('b'):
                self.sentence_builder.backspace()
            elif key == ord('t'):
                new_state = self.tts.toggle()
                print(f"[Audio] TTS voice is now {'ENABLED' if new_state else 'DISABLED'}")
            elif key == ord('m'):
                idx = self.MODES.index(self.mode) if self.mode in self.MODES else 0
                next_mode = self.MODES[(idx + 1) % len(self.MODES)]
                if next_mode == "custom5" and not os.path.exists(os.path.join(self.custom5_dir, "sign_language_model.onnx")):
                    next_mode = "sentences15"
                self._load_mode_engine(next_mode)
                self.confidence_threshold = 0.50 if next_mode == "custom5" else 0.35
                self.sentence_builder.confidence_threshold = self.confidence_threshold
                self.sentence_builder.clear()
                self.sequence_buffer.clear()
                self.last_pred_label = "Waiting..."
                self.last_confidence = 0.0
            elif key in [ord('+'), ord('=')]:
                self.confidence_threshold = min(self.confidence_threshold + 0.05, 0.95)
                self.sentence_builder.confidence_threshold = self.confidence_threshold
            elif key in [ord('-'), ord('_')]:
                self.confidence_threshold = max(self.confidence_threshold - 0.05, 0.20)
                self.sentence_builder.confidence_threshold = self.confidence_threshold

        cap.release()
        cv2.destroyAllWindows()
        self.detector.close()
        self.tts.shutdown()
        print("[Shutdown] Translator session closed safely.")

    def run_headless_verification(self, num_frames: int = 60):
        """Simulate real-time camera feed to verify pipeline stability without GUI display."""
        print(f"[Verification] Running {num_frames} simulated real-time frames...")
        dummy_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        for i in range(num_frames):
            _ = self.process_frame(dummy_frame)
            if i % 20 == 0:
                print(f"  Frame {i}/{num_frames} | FPS: {self.fps:.1f} | Display: {self.last_pred_label}")
        self.detector.close()
        self.tts.shutdown()
        print("[Verification] Headless real-time simulation completed with zero errors!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--headless", action="store_true", help="Run automated self-test verification")
    parser.add_argument("--mode", type=str, choices=["custom5", "sentences15", "all51"], default=None,
                        help="Recognition mode (default: custom5)")
    parser.add_argument("--all-signs", action="store_true", help="Shortcut for --mode all51")
    args = parser.parse_args()

    chosen_mode = args.mode or ("all51" if args.all_signs else "custom5")
    app = ISLTranslatorApp(config_path=args.config, mode=chosen_mode)
    if args.headless:
        app.run_headless_verification()
    else:
        app.run(camera_idx=args.camera)
