import cv2
import numpy as np
from rtmlib import Body
from tqdm import tqdm
import contextlib
import io
import onnxruntime
from coco_class import proportions

from coco_class import CocoPoseFrame

onnxruntime.set_default_logger_severity(3)


def get_all_angles_from_video(video, destination):
    cap = cv2.VideoCapture(video)
    angles = []

    device = "cpu"  # cpu, cuda, mps
    backend = "onnxruntime"  # opencv, onnxruntime, openvino
    openpose_skeleton = (
        False  # True for openpose-style (required for animals), False for mmpose-style
    )

    with contextlib.redirect_stdout(io.StringIO()):
        body = Body(
            to_openpose=openpose_skeleton,
            mode="performance",  # 'performance', 'lightweight', 'balanced'. Default: 'balanced'
            backend=backend,
            device=device,
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for i in tqdm(range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()

        frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = clahe.apply(gray)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        keypoints, scores = body(frame)
        pose = CocoPoseFrame(keypoints[0], scores[0])

        tmp = pose.get_all_angles_from_frame(8)

        if tmp is not None:
            angles.append([i, i / fps] + tmp)

    headers = ["Frame", "Time"] + list(CocoPoseFrame.get_angle_labels())
    np.savetxt(
        destination,
        np.array(angles),
        delimiter=",",
        fmt="%s",
        header=",".join(headers),
        comments="",
    )

def get_angles_and_distances_from_video(video, min_keypoints=8, min_score=0.5):
    cap = cv2.VideoCapture(video)
    rows = []

    device = "cpu"  # cpu, cuda, mps
    backend = "onnxruntime"  # opencv, onnxruntime, openvino
    openpose_skeleton = (
        False  # True for openpose-style (required for animals), False for mmpose-style
    )

    with contextlib.redirect_stdout(io.StringIO()):
        body = Body(
            to_openpose=openpose_skeleton,
            mode="performance",  # 'performance', 'lightweight', 'balanced'. Default: 'balanced'
            backend=backend,
            device=device,
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for i in tqdm(range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()

        frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = clahe.apply(gray)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        keypoints, scores = body(frame)
        pose = CocoPoseFrame(keypoints[0], scores[0])

        frame_angles = pose.get_all_angles_from_frame(min_keypoints, min_score)
        frame_distances = pose.get_all_distances_from_frame(min_keypoints, min_score)

        if frame_angles is not None:
            rows.append([i, i / fps] + frame_angles + frame_distances)

    return rows

def get_distances_from_video(video, destination):
    cap = cv2.VideoCapture(video)
    distances = []

    device = "cpu"  # cpu, cuda, mps
    backend = "onnxruntime"  # opencv, onnxruntime, openvino
    openpose_skeleton = (
        False  # True for openpose-style (required for animals), False for mmpose-style
    )

    with contextlib.redirect_stdout(io.StringIO()):
        body = Body(
            to_openpose=openpose_skeleton,
            mode="performance",  # 'performance', 'lightweight', 'balanced'. Default: 'balanced'
            backend=backend,
            device=device,
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for i in tqdm(range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()

        frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = clahe.apply(gray)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        keypoints, scores = body(frame)
        pose = CocoPoseFrame(keypoints[0], scores[0])
        tmp = pose.get_all_distances_from_frame(8, 0.5)

        if tmp is not None:
            distances.append([i, i / fps] + tmp)

    headers = ["Frame", "Time"] + list(proportions.keys())
    np.savetxt(
        destination,
        np.array(distances),
        delimiter=",",
        fmt="%s",
        header=",".join(headers),
        comments="",
    )

    return distances
