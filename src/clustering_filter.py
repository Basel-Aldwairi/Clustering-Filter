import numpy as np
import pickle
import time
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from tornado.autoreload import start

with open("../data/frames.pkl", "rb") as f:
    frame_data = pickle.load(f)


start_time = time.time()

clustered_frames = []
for i, (frame, capture_time) in enumerate(frame_data):

    frame_time = time.time()

    pixels = frame.reshape(-1, 3)

    scaler = StandardScaler()
    sclaed_pixels = scaler.fit_transform(pixels)

    model = MiniBatchKMeans(n_clusters=4, batch_size=128)
    labels = model.fit_predict(sclaed_pixels)
    centroids = model.cluster_centers_

    clustered_pixels = centroids[labels]
    clustered_pixels_ = scaler.inverse_transform(clustered_pixels).astype(np.uint8).reshape(frame.shape)

    data = clustered_pixels_, capture_time
    clustered_frames.append(data)

    frame_time = time.time() - frame_time

    print(f'Frame {i} : {frame_time}s')


finish_time = time.time() - start_time

print(f'Finished in {finish_time}s')

with open("../data/clustered_frames.pkl", "wb") as f:
    pickle.dump(clustered_frames, f)
