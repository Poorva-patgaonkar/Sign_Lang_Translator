"""
MediaPipe Dual-Hand Detector Module.
Wraps MediaPipe Hands to extract, align, and render 21 3D landmarks for up to 2 hands.

IMPORTANT: Uses multi_hand_world_landmarks (metric 3D space, hand-centre origin)
instead of image-space landmarks so the coordinate system matches the synthetic
training data (true 3D Cartesian, +Y upward, scale-invariant from wrist).
"""
from typing import Tuple, Any
import cv2
import numpy as np
import mediapipe as mp


class MediaPipeHandsDetector:
    """
    Tracks and extracts dual-hand landmarks using MediaPipe.
    Output: standard (126,) feature vector [left_hand (63,), right_hand (63,)].

    Uses WORLD landmarks (multi_hand_world_landmarks) which are:
    - In real-world (metric) coordinates, hand-centered at wrist
    - Y-axis points UP (thumb-side), matching the synthetic data convention
    - Scale is consistent across camera distances
    This eliminates the image-space Y-inversion and aspect-ratio distortion
    that caused the model to see upside-down hands during live inference.
    """
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5
    ):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

    def extract_landmarks(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Any]:
        """
        Process a BGR video frame and extract dual-hand WORLD landmarks.
        Returns:
            features: np.ndarray of shape (126,) -> [left_hand (63,), right_hand (63,)]
            presence: np.ndarray of shape (2,) -> [left_present, right_present] (1.0 or 0.0)
            results: raw MediaPipe solution output for drawing
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self.hands.process(frame_rgb)
        frame_rgb.flags.writeable = True

        left_hand = np.zeros((21, 3), dtype=np.float32)
        right_hand = np.zeros((21, 3), dtype=np.float32)
        left_present = 0.0
        right_present = 0.0

        # Use world landmarks: true 3D metric space, wrist-centered, +Y upward
        # This matches the coordinate convention in the biomechanical synthetic generator
        world_lms = results.multi_hand_world_landmarks
        handedness_list = results.multi_handedness

        if world_lms and handedness_list:
            for hand_world_lms, handedness in zip(world_lms, handedness_list):
                label = handedness.classification[0].label  # 'Left' or 'Right'
                # MediaPipe world coords: x=right, y=DOWN (image convention), z=away from camera.
                # Negate Y so +Y points UPWARD, matching our biomechanical synthetic dataset.
                coords = np.array(
                    [[lm.x, -lm.y, lm.z] for lm in hand_world_lms.landmark],
                    dtype=np.float32
                )
                # Note: MediaPipe labels are mirrored (image is already flipped in app.py)
                if label == "Left":
                    left_hand = coords
                    left_present = 1.0
                else:
                    right_hand = coords
                    right_present = 1.0

        features = np.concatenate([left_hand.flatten(), right_hand.flatten()], axis=0)
        presence = np.array([left_present, right_present], dtype=np.float32)
        return features, presence, results

    def draw_landmarks(self, frame_bgr: np.ndarray, results: Any) -> np.ndarray:
        """
        Draw landmarks and connections onto the frame.
        Note: Always uses image-space landmarks for drawing (correct screen positions).
        """
        annotated_frame = frame_bgr.copy()
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    annotated_frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
        return annotated_frame

    def close(self):
        """Release MediaPipe resources."""
        if hasattr(self, "hands") and self.hands:
            self.hands.close()
