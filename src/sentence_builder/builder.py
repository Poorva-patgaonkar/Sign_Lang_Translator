"""
Sentence Builder and Temporal Smoothing Engine.
Implements:
1. Strict 'No Hand = No Prediction' gating.
2. Majority-vote temporal smoothing over rolling window.
3. Robust Debounce Rule:
   A sign is only appended if:
   - It differs from the last appended sign, OR
   - The hand has left the frame and returned, OR
   - A hold-time cooldown (1.5s) has passed.
4. Consecutive confirmation reset to prevent runaway repeating characters (e.g. 'FFFFFF').
5. Word boundaries on hand drop, plus backspace and clear controls.
"""
import time
from collections import deque, Counter
from typing import List, Optional, Dict, Any


class SentenceBuilder:
    """
    Finite-state machine that turns raw frame predictions into clean, debounce-safe sentences.
    """
    def __init__(
        self,
        confidence_threshold: float = 0.75,
        smoothing_window: int = 5,
        min_consecutive_detections: int = 4,
        debounce_seconds: float = 1.5,
        no_hand_boundary_frames: int = 10,
        sentence_pause_frames: int = 15,
        uncertain_message: str = "Please repeat"
    ):
        self.confidence_threshold = confidence_threshold
        self.smoothing_window = smoothing_window
        self.min_consecutive_detections = min_consecutive_detections
        self.debounce_seconds = debounce_seconds
        self.no_hand_boundary_frames = no_hand_boundary_frames
        self.sentence_pause_frames = sentence_pause_frames
        self.uncertain_message = uncertain_message

        # State tracking
        self.prediction_history: deque[str] = deque(maxlen=smoothing_window)
        self.consecutive_count = 0
        self.last_candidate = ""
        self.last_confirmed_word = ""
        self.last_confirmation_time = 0.0

        # Hand presence and transition state
        self.no_hand_frames_count = 0
        self.hand_left_and_returned = True  # Initially true so first sign can be confirmed
        self.is_word_boundary_active = False
        self.has_unspoken_sentence = False

        # Assembled sentence (tokens)
        self.words: List[str] = []

    def update(
        self,
        raw_prediction: Optional[str],
        confidence: float,
        hands_detected: bool
    ) -> Dict[str, Any]:
        """
        Process a single inference frame.
        Rule: If no hand is detected, return immediately with 'No Hand' and NO prediction.
        """
        now = time.time()
        new_word_appended = False
        appended_word = None

        # -------------------------------------------------------------
        # RULE 5: NO HAND = NO PREDICTION
        # -------------------------------------------------------------
        if not hands_detected or raw_prediction is None:
            self.no_hand_frames_count += 1
            self.prediction_history.clear()
            self.consecutive_count = 0
            self.last_candidate = ""

            # When hands have been absent for at least 5 frames, mark that hand has left
            if self.no_hand_frames_count >= 5:
                self.hand_left_and_returned = True

            # If hands have been gone long enough, trigger word boundary space
            if self.no_hand_frames_count == self.no_hand_boundary_frames:
                self.is_word_boundary_active = True
                if self.words and self.words[-1] != " ":
                    self.words.append(" ")

            # Utterance pause: emit complete natural sentence to speak once
            completed_sentence = None
            if (
                self.no_hand_frames_count >= self.sentence_pause_frames
                and self.has_unspoken_sentence
            ):
                spoken = self.get_spoken_sentence()
                if spoken:
                    completed_sentence = spoken
                self.has_unspoken_sentence = False

            return {
                "display_label": "No Hand",
                "is_confident": False,
                "current_sentence": self.get_sentence(),
                "spoken_sentence": self.get_spoken_sentence(),
                "new_word": None,
                "completed_sentence": completed_sentence,
                "streak": 0
            }

        # Hand is detected: reset absence counter
        self.no_hand_frames_count = 0

        # -------------------------------------------------------------
        # CONFIDENCE GATING & TEMPORAL SMOOTHING
        # -------------------------------------------------------------
        if confidence >= self.confidence_threshold:
            self.prediction_history.append(raw_prediction)
        else:
            self.prediction_history.append(self.uncertain_message)

        # Majority voting
        if len(self.prediction_history) > 0:
            vote_counts = Counter(self.prediction_history)
            smoothed_label, vote_count = vote_counts.most_common(1)[0]
        else:
            smoothed_label = self.uncertain_message

        is_confident = (smoothed_label != self.uncertain_message)
        current_display = smoothed_label if is_confident else self.uncertain_message

        # -------------------------------------------------------------
        # RULE 4: DEBOUNCE & CONFIRMATION
        # -------------------------------------------------------------
        if is_confident:
            if smoothed_label == self.last_candidate:
                self.consecutive_count += 1
            else:
                self.last_candidate = smoothed_label
                self.consecutive_count = 1

            # Only consider confirmation if smoothed sign has been held for min_consecutive_detections
            if self.consecutive_count >= self.min_consecutive_detections:
                time_since_last_confirm = now - self.last_confirmation_time

                # Debounce conditions (all 3 permitted triggers):
                # Trigger A: Different sign from last confirmed sign
                differs_from_last = (smoothed_label != self.last_confirmed_word)
                # Trigger B: Hand left the frame and returned
                hand_returned = self.hand_left_and_returned
                # Trigger C: Continuous hold cooldown has passed (e.g. 1.5 seconds)
                cooldown_passed = (time_since_last_confirm >= self.debounce_seconds)

                can_append = differs_from_last or hand_returned or cooldown_passed

                if can_append:
                    self._append_token(smoothed_label)
                    self.last_confirmed_word = smoothed_label
                    self.last_confirmation_time = now
                    # Crucial reset: once appended, reset hand_returned and streak to stop repeats
                    self.hand_left_and_returned = False
                    self.consecutive_count = 0
                    self.is_word_boundary_active = False
                    new_word_appended = True
                    appended_word = smoothed_label
        else:
            self.consecutive_count = 0
            self.last_candidate = ""

        return {
            "display_label": current_display,
            "is_confident": is_confident,
            "current_sentence": self.get_sentence(),
            "spoken_sentence": self.get_spoken_sentence(),
            "new_word": appended_word if new_word_appended else None,
            "completed_sentence": None,
            "streak": self.consecutive_count
        }

    def _append_token(self, token: str) -> None:
        """
        Appends word or single letter.
        Single letters (A-Z, 0-9) concatenate without spaces;
        Words (hello, water, etc.) append with spacing.
        """
        is_word = len(token) > 1
        self.has_unspoken_sentence = True

        if not self.words:
            self.words.append(token)
            if is_word:
                self.words.append(" ")
            return

        last_item = self.words[-1]

        if is_word:
            if last_item != " ":
                self.words.append(" ")
            self.words.append(token)
            self.words.append(" ")
        else:
            # Single character
            self.words.append(token)

    def backspace(self) -> None:
        """Remove the last appended token."""
        if not self.words:
            return
        if self.words[-1] == " ":
            self.words.pop()
        if self.words:
            self.words.pop()
        self.last_confirmed_word = ""
        self.hand_left_and_returned = True

    def clear(self) -> None:
        """Clear the entire running sentence and reset state."""
        self.words.clear()
        self.prediction_history.clear()
        self.consecutive_count = 0
        self.last_candidate = ""
        self.last_confirmed_word = ""
        self.last_confirmation_time = 0.0
        self.hand_left_and_returned = True
        self.has_unspoken_sentence = False

    def get_sentence(self) -> str:
        """Return formatted raw token sentence."""
        raw = "".join(self.words)
        return " ".join(raw.split())

    def get_spoken_sentence(self) -> str:
        """
        Convert raw ISL gloss tokens into a natural, capitalized, punctuated English sentence
        so text-to-speech and HUD output read/sound like full sentences.
        """
        raw = self.get_sentence()
        if not raw:
            return ""

        lower = raw.lower().strip()

        # Direct natural phrase mappings for common ISL gloss combinations
        phrase_map = {
            # Greetings & Courtesies
            "hello": "Hello!",
            "good morning": "Good morning!",
            "hello good morning": "Hello, good morning!",
            "thank you": "Thank you!",
            "thank you doctor": "Thank you, doctor!",
            "doctor thank you": "Thank you, doctor!",
            "thank you help": "Thank you for your help!",
            "help thank you": "Thank you for your help!",
            "sorry": "I am sorry.",
            "hello sorry": "Hello, I am sorry.",
            # Requests (Water, Food, Help)
            "please": "Please.",
            "water": "I need water.",
            "please water": "Can I have some water, please?",
            "water please": "Can I have some water, please?",
            "help water": "Please help me get some water.",
            "please help water": "Please help me get some water.",
            "food": "I would like some food.",
            "please food": "Can I have some food, please?",
            "food please": "Can I have some food, please?",
            "good food": "The food is good.",
            "food good": "The food is good.",
            "help": "Please help me.",
            "please help": "Please help me.",
            "help please": "Please help me.",
            "help doctor": "Please help, I need a doctor!",
            "doctor help": "Please help, I need a doctor!",
            "please help doctor": "Please help, I need a doctor!",
            "help school": "I need help at school.",
            # Questions (Where)
            "where": "Where is it?",
            "where water": "Where is the water?",
            "water where": "Where is the water?",
            "where food": "Where is the food?",
            "food where": "Where is the food?",
            "where doctor": "Where is the doctor?",
            "doctor where": "Where is the doctor?",
            "where school": "Where is the school?",
            "school where": "Where is the school?",
            "please where doctor": "Excuse me, where is the doctor?",
            "please where school": "Excuse me, where is the school?",
            "hello where doctor": "Hello, where is the doctor?",
            "hello where school": "Hello, where is the school?",
            "where name": "What is your name?",
            "name where": "What is your name?",
            # Yes / No / Responses
            "yes": "Yes.",
            "no": "No.",
            "yes please": "Yes, please.",
            "no thank you": "No, thank you.",
            "yes thank you": "Yes, thank you.",
            "good": "Good.",
            "yes good": "Yes, that is good.",
            "no good": "Not good.",
            "yes water": "Yes, I would like water.",
            "yes food": "Yes, I would like food.",
        }
        if lower in phrase_map:
            return phrase_map[lower]

        # Handle "<greeting> name <X>" or "name <X>" patterns
        if lower.startswith("good morning name ") and len(raw) > 18:
            return f"Good morning, my name is {raw[18:].strip()}."
        if lower.startswith("hello name ") and len(raw) > 11:
            return f"Hello, my name is {raw[11:].strip()}."
        if lower.startswith("name ") and len(raw) > 5:
            return f"My name is {raw[5:].strip()}."

        # General natural formatting: capitalize first letter and add punctuation
        formatted = raw[0].upper() + raw[1:]
        if not formatted.endswith((".", "!", "?")):
            formatted += "?" if "where" in lower.split() else "."
        return formatted
