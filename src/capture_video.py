import numpy as np
import cv2
import pickle
import time


camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot open camera")
    exit()

i = 0

frame_data = []

start_rec = time.time()

rec_time = 5

while time.time() - start_rec < rec_time:

    start_time = time.time()

    ret, frame = camera.read()

    frame = cv2.flip(frame, 1)

    cv2.imshow('frame', frame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    capture_time = time.time() - start_time

    data = (frame, capture_time)
    frame_data.append(data)

    print(capture_time)
    i += 1

camera.release()
cv2.destroyAllWindows()



with open("../data/frames.pkl", "wb") as f:
    pickle.dump(frame_data, f)