import numpy as np
import cv2
import pickle
import time

with open("../data/clustered_frames.pkl", "rb") as f:
    frame_data = pickle.load(f)


for i, (frame, capture_time) in enumerate(frame_data):
    cv2.imshow("Applied Filter", frame)
    if cv2.waitKey(int(capture_time * 1000)) & 0xFF == ord("q"):
        break