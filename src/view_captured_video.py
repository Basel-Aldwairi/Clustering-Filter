import cv2
import pickle

with open("../data/frames.pkl", "rb") as f:
    frame_data = pickle.load(f)


fps = 36
frame_duration = int(1 / fps * 1000)
for frame, capture_time in frame_data:
    cv2.imshow("frame", frame)
    if cv2.waitKey(int(capture_time * 1000)) & 0xFF == ord('q'):
        break