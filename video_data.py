import cv2
import numpy as np
from tqdm import tqdm
from coco_class import proportions

from coco_class import CocoPoseFrame

## model and get_keypoints come from models.py, e.g. load_rtmlib() and get_rtmlib_keypoints


def preprocess_frame(frame, clahe):
    frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = clahe.apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def get_poses_from_video(video, model, get_keypoints):
    # (frame number, time, pose) for every frame of the video
    cap = cv2.VideoCapture(video)
    poses = []

    fps = cap.get(cv2.CAP_PROP_FPS)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for i in tqdm(range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()

        frame = preprocess_frame(frame, clahe)

        keypoints, scores = get_keypoints(model, frame)
        poses.append((i, i / fps, CocoPoseFrame(keypoints, scores)))

    return poses


def save_rows(destination, rows, labels):
    headers = ["Frame", "Time"] + list(labels)
    np.savetxt(
        destination,
        np.array(rows),
        delimiter=",",
        fmt="%s",
        header=",".join(headers),
        comments="",
    )


def get_all_angles_from_video(video, destination, model, get_keypoints):
    angles = []
    for i, time, pose in get_poses_from_video(video, model, get_keypoints):
        tmp = pose.get_all_angles_from_frame(8)
        if tmp is not None:
            angles.append([i, time] + tmp)

    save_rows(destination, angles, CocoPoseFrame.get_angle_labels())


def get_angles_and_distances_from_video(video, model, get_keypoints, min_keypoints=8, min_score=0.5):
    rows = []
    for i, time, pose in get_poses_from_video(video, model, get_keypoints):
        frame_angles = pose.get_all_angles_from_frame(min_keypoints, min_score)
        frame_distances = pose.get_all_distances_from_frame(min_keypoints, min_score)
        if frame_angles is not None:
            rows.append([i, time] + frame_angles + frame_distances)

    return rows


def get_distances_from_video(video, destination, model, get_keypoints):
    distances = []
    for i, time, pose in get_poses_from_video(video, model, get_keypoints):
        tmp = pose.get_all_distances_from_frame(8, 0.5)
        if tmp is not None:
            distances.append([i, time] + tmp)

    save_rows(destination, distances, proportions.keys())

    return distances
