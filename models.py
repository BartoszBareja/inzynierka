import contextlib
import io
import os

import numpy as np
import onnxruntime
from rtmlib import Body
from ultralytics import YOLO

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

onnxruntime.set_default_logger_severity(3)

## Every model has a load_ function and a get_..._keypoints(model, frame) function.
## get_..._keypoints returns (keypoints, scores) of one person in the 17 COCO keypoints order,
## keypoints shape (17, 2), scores shape (17,), which is what CocoPoseFrame takes.

YOLO_DIR = "models/yolo"


def load_rtmlib(mode="performance", device="cpu", backend="onnxruntime"):
    # models are downloaded by rtmlib on the first run
    with contextlib.redirect_stdout(io.StringIO()):
        return Body(
            to_openpose=False,
            mode=mode,  # 'performance', 'lightweight', 'balanced'
            backend=backend,  # opencv, onnxruntime, openvino
            device=device,  # cpu, cuda, mps
        )


def get_rtmlib_keypoints(model, frame):
    keypoints, scores = model(frame)
    return keypoints[0], scores[0]


def load_yolo(weights="yolov8m-pose.pt"):
    # a missing official checkpoint is downloaded into YOLO_DIR by ultralytics
    os.makedirs(YOLO_DIR, exist_ok=True)
    return YOLO(f"{YOLO_DIR}/{weights}")


def get_yolo_keypoints(model, frame):
    result = model(frame, verbose=False)[0]

    # no person detected: all scores 0, so the frame filters reject the frame
    if result.keypoints is None or len(result.keypoints) == 0:
        return np.zeros((17, 2)), np.zeros(17)

    return result.keypoints.xy[0].cpu().numpy(), result.keypoints.conf[0].cpu().numpy()


