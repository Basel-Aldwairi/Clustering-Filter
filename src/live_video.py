import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans, KMeans, Birch
from sklearn.preprocessing import StandardScaler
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

    w,h = frame.shape[:2]\

    factor = 2
    new_w, new_h = int(w / factor), int(h / factor)

    reshaped = cv2.resize(frame, (new_h, new_w))
    pixels = reshaped.reshape(-1, 3)
    scaler = StandardScaler()
    pixels_scaled = scaler.fit_transform(pixels)

    model = MiniBatchKMeans(n_clusters=4, batch_size=1024)
    labels = model.fit_predict(pixels_scaled)
    centroids = model.cluster_centers_

    clustered_frame_scaled = centroids[labels]
    clustered_frame  = scaler.inverse_transform(clustered_frame_scaled).astype(np.uint8).reshape(reshaped.shape)

    # clustered_frame = frame

    clustered_frame = cv2.resize(clustered_frame, (h, w))

    cv2.imshow('Live camera feed', clustered_frame)

    processing_time = time.time() - start_time

    wait_time = max(1, int((frame_duration-processing_time)) * 1000)

    # print(processing_time, wait_time)

    if cv2.waitKey(wait_time) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()