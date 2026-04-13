import cv2
import mediapipe as mp
import pyttsx3
import time

# ------------------ INIT ------------------
engine = pyttsx3.init()
engine.setProperty('rate', 150)

def speak(text):
    engine.say(text)
    engine.runAndWait()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# ------------------ GESTURE MAP ------------------
gesture_map = {
    (0,0,0,0,0): "Hello",
    (0,1,0,0,0): "One",
    (0,1,1,0,0): "Two",
    (0,1,1,1,0): "Three",
    (0,1,1,1,1): "Four",
    (1,1,1,1,1): "Five",

    (1,0,0,0,0): "Good",
    (1,1,0,0,1): "I Love You",
    (0,1,0,1,0): "Help",
    (1,0,0,0,1): "Sorry",
    (1,1,1,0,0): "Victory",
    (0,1,1,0,1): "Yes",
    (1,1,1,0,1): "No",
    (0,0,1,0,0): "Food",
    (1,0,1,0,1): "Emergency"
}

# ------------------ VARIABLES ------------------
cap = cv2.VideoCapture(0)

prev_text = ""
last_spoken = time.time()  # FIXED

# ------------------ MAIN LOOP ------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    text = ""
    fingers = []

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            lm_list = []

            for id, lm in enumerate(hand.landmark):
                lm_list.append(lm)

            # --------- FINGER DETECTION ----------
            # Thumb
            if lm_list[4].x > lm_list[3].x:
                fingers.append(1)
            else:
                fingers.append(0)

            # Other fingers
            for tip in [8, 12, 16, 20]:
                if lm_list[tip].y < lm_list[tip - 2].y:
                    fingers.append(1)
                else:
                    fingers.append(0)

            key = tuple(fingers)
            text = gesture_map.get(key, "")

            # --------- SPEAK LOGIC ----------
            if text != "" and text != prev_text and time.time() - last_spoken > 2:
                speak(text)
                prev_text = text
                last_spoken = time.time()

            # Draw landmarks
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # ------------------ UI ------------------
    cv2.putText(frame, f'Gesture: {text}', (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f'Fingers: {fingers}', (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.putText(frame, "Press ESC to Exit", (10, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("Sign Language Detector", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# ------------------ CLEANUP ------------------
cap.release()
cv2.destroyAllWindows()