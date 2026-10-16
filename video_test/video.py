import cv2
import numpy as np

video = cv2.VideoCapture("../test_data/KinectRecordingTest.avi")

alpha = 1
beta = 50

for i in range(100, int(video.get(cv2.CAP_PROP_FRAME_COUNT)), 100):
    video.set(cv2.CAP_PROP_POS_FRAMES, i)
    ret, frame = video.read()
    cv2.imwrite(f"../test_data/KinectRecordingTest_{i}.jpg", frame)

    new_image = np.zeros(frame.shape, frame.dtype)
    for y in range(frame.shape[0]):
        for x in range(frame.shape[1]):
            for c in range(frame.shape[2]):
                new_image[y, x, c] = np.clip(alpha * frame[y, x, c] + beta, 0, 255)

    cv2.imwrite(f"../test_data/KinectRecording_brighterTest_{i}.jpg", new_image)
