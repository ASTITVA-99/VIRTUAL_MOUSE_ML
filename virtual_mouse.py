import cv2
import mediapipe as mp
import pyautogui

# Screen size
screen_width, screen_height = pyautogui.size()

# MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            # Index finger tip
            index_x = int(hand_landmarks.landmark[8].x * w)
            index_y = int(hand_landmarks.landmark[8].y * h)

            # Thumb tip
            thumb_y = int(hand_landmarks.landmark[4].y * h)

            # Move mouse
            mouse_x = screen_width * index_x / w
            mouse_y = screen_height * index_y / h
            pyautogui.moveTo(mouse_x, mouse_y)

            # Click gesture
            if abs(index_y - thumb_y) < 25:
                pyautogui.click()
                pyautogui.sleep(0.3)

    cv2.imshow("Virtual Mouse - Hand Gesture", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
