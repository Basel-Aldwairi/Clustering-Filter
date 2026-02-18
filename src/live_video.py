import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans, KMeans
import time

cam = cv2.VideoCapture(0)
target_fps = 30
frame_duration = 1 / target_fps


if not cam.isOpened():
    print('camera not opened')
    exit(0)

while True:

    start_time = time.time()

    ret, frame = cam.read()

    if not ret:
        print('camera not read')
        break

    frame = cv2.flip(frame, 1)

    w,h = frame.shape[:2]
    new_w, new_h = w//2, h//2

    reshaped = cv2.resize(frame, (new_h, new_w))
    pixels = reshaped.reshape(-1, 3)
    model = MiniBatchKMeans(n_clusters=4, batch_size=32)
    labels = model.fit_predict(pixels)
    centroids = model.cluster_centers_

    clustered_frame = centroids[labels].astype(np.uint8).reshape(reshaped.shape)
    # clustered_frame = frame

    cv2.imshow('Live camera feed', clustered_frame)

    processing_time = time.time() - start_time

    wait_time = max(1, int((frame_duration-processing_time) * 1000))

    if cv2.waitKey(wait_time) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()