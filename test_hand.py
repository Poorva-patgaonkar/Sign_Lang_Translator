import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)  # try 1 if the window is black
print("Camera opened:", cap.isOpened())

with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5) as hands:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("No frame from camera")
            break
        frame = cv2.flip(frame, 1)
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        n = len(result.multi_hand_landmarks) if result.multi_hand_landmarks else 0
        if n:
            for h in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, h, mp_hands.HAND_CONNECTIONS)
        cv2.putText(frame, f"Hands: {n}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Hand test (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cap.release()
cv2.destroyAllWindows()