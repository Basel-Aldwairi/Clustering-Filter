import cv2
import mediapipe as mp
import numpy as np

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 600)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 500)

mp_drawing = mp.solutions.drawing_utils

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

canvas = np.zeros((480, 640, 3), dtype="uint8")
mask = np.zeros((480, 640, 3), dtype="uint8")
mask.fill(255)
# frame_drawn = np.zeros_like(canvas)

while True:

    success, frame = cap.read()
    if not success:
        break


    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frame_rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # print(hand_landmarks)
            mp_drawing.draw_landmarks(frame_rgb, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            h, w, c = frame.shape

            index_finger = hand_landmarks.landmark[8]
            cx, cy = int(index_finger.x * w), int(index_finger.y * h)

            cv2.circle(canvas, (cx, cy), 15, (0, 255, 255), cv2.FILLED)
            cv2.circle(mask, (cx, cy), 15, (0, 0, 0), cv2.FILLED)

    frame_rgb = (frame_rgb & mask) + canvas


    frame_drawn = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    cv2.imshow("Frame", frame_drawn)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break