import contextlib
import io
import os
import cv2
import numpy as np
import onnxruntime
from ultralytics import YOLO
from transformers import AutoProcessor, VitPoseForPoseEstimation, AutoImageProcessor, AutoModelForPoseEstimation
import torch

SAPIENS2 = "facebook/sapiens2-pose-1b"
SAPIENS2_TO_COCO = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]
VITPOSE = "usyd-community/vitpose-base-simple"
VITPOSE_PLUS = "usyd-community/vitpose-plus-large"
# RTMPose-l, body8 (7 datasets), COCO 17 keypoints, 384x288 input, COCO AP 0.783; the official ONNX export of the
# checkpoint, run by rtmlib on onnxruntime (downloaded on the first run to ~/.cache/rtmlib/hub/checkpoints)
RTMPOSE_ONNX = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
                "rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.zip")
RTMPOSE_INPUT = (288, 384)  # width, height
# COCO keypoint of the other side (left <-> right), for the flip test of RTMPose
COCO_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

onnxruntime.set_default_logger_severity(3)
# loads the CUDA/cuDNN libraries installed by onnxruntime-gpu[cuda,cudnn] from site-packages,
# without it the CUDA provider fails to load and onnxruntime silently falls back to the CPU
onnxruntime.preload_dlls()

## Every model has a load_ function and a get_..._keypoints(model, frame) function.
## get_..._keypoints returns (keypoints, scores) of one person in the 17 COCO keypoints order,
## keypoints shape (17, 2), scores shape (17,), which is what CocoPoseFrame takes.

# paths relative to this file (src/ -> the project folder), so they work from any working directory
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test_video", "models")
YOLO_POSE = "yolo26l-pose.pt"  # person detector for the top-down models, and the YOLO pose model
# device of the pose models: the GPU if torch sees one, otherwise the CPU; CPU only: hide the GPU before the first
# import of torch (CUDA_VISIBLE_DEVICES="", see pipelines/get_points.py USE_CPU), YOLO then also runs on the CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_detector(weights=YOLO_POSE):
    # person boxes for the top-down models (ViTPose, ViTPose++, Sapiens2); a pose model also gives boxes,
    # its only class is 0 = person
    return YOLO(os.path.join(MODELS_DIR, weights))


def load_rtmpose(onnx_model=RTMPOSE_ONNX, device=DEVICE, detector=YOLO_POSE):
    # top-down: the person box comes from our YOLO detector (load_detector), RTMPose only does the pose
    from rtmlib import RTMPose
    return load_detector(detector), RTMPose(onnx_model, model_input_size=RTMPOSE_INPUT, backend="onnxruntime",
                                            device=device)


def get_rtmpose_keypoints(model, frame):
    # the same as the RTMPose of mmpose (config rtmpose-l_8xb256-420e_body8-384x288): box padded by 1.25, flip test
    # (the mean of the image and of the mirrored image), score = the lower of the x and y maxima (rtmlib alone takes
    # their mean and has no flip test)
    detector, rtmpose = model
    result = detector(frame, classes=[0], verbose=False)[0]  # class 0 = person
    if len(result.boxes) == 0:
        return np.zeros((17, 2)), np.zeros(17)

    # the most confident person, box as x1, y1, x2, y2
    box = result.boxes.xyxy[result.boxes.conf.argmax()].cpu().numpy()
    # RGB like the data_preprocessor of mmpose (bgr_to_rgb=True), the mean and std of rtmlib are in the RGB order
    image, center, scale = rtmpose.preprocess(frame[:, :, ::-1], box)
    simcc_x, simcc_y = rtmpose.inference(image)
    flip_x, flip_y = rtmpose.inference(image[:, ::-1])
    simcc_x = ((simcc_x + flip_x[:, COCO_FLIP, ::-1]) / 2)[0]  # (17, 2 * width)
    simcc_y = ((simcc_y + flip_y[:, COCO_FLIP]) / 2)[0]  # (17, 2 * height)

    keypoints = np.stack([simcc_x.argmax(1), simcc_y.argmax(1)], axis=1) / 2.0  # simcc_split_ratio = 2
    scores = np.minimum(simcc_x.max(1), simcc_y.max(1))
    keypoints = keypoints / np.array(RTMPOSE_INPUT) * scale + center - scale / 2  # back to the frame
    return keypoints, scores


def load_yolo(weights=YOLO_POSE):
    return YOLO(os.path.join(MODELS_DIR, weights))


def get_yolo_keypoints(model, frame):
    result = model(frame, verbose=False)[0]

    # no person detected: all scores 0, so the frame filters reject the frame
    if result.keypoints is None or len(result.keypoints) == 0:
        return np.zeros((17, 2)), np.zeros(17)

    return result.keypoints.xy[0].cpu().numpy(), result.keypoints.conf[0].cpu().numpy()

def load_vitpose(name=VITPOSE, device=DEVICE):
    # person detector (ViTPose is top-down: it needs a box) + ViTPose, weights from HuggingFace
    detector = load_detector()
    processor = AutoProcessor.from_pretrained(name)
    model = VitPoseForPoseEstimation.from_pretrained(name).to(device)
    return detector, processor, model

def get_vitpose_keypoints(model, frame):
    detector, processor, vitpose = model
    result = detector(frame, classes=[0], verbose=False)[0]  # class 0 = person
    if len(result.boxes) == 0:
        return np.zeros((17, 2)), np.zeros(17)

    x1, y1, x2, y2 = result.boxes.xyxy[result.boxes.conf.argmax()].cpu().numpy()
    boxes = [[[x1, y1, x2 - x1, y2 - y1]]]  # one image, one person, COCO format x, y, w, h

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inputs = processor(image, boxes=boxes, return_tensors="pt").to(vitpose.device)
    with torch.no_grad():
        outputs = vitpose(**inputs)
    pose = processor.post_process_pose_estimation(outputs, boxes=boxes)[0][0]
    return pose["keypoints"].cpu().numpy(), pose["scores"].cpu().numpy()

def load_vitpose_plus(name=VITPOSE_PLUS, device=DEVICE):
    # person detector (ViTPose is top-down: it needs a box) + ViTPose, weights from HuggingFace
    detector = load_detector()
    processor = AutoProcessor.from_pretrained(name)
    model = VitPoseForPoseEstimation.from_pretrained(name).to(device)
    return detector, processor, model

def get_vitpose_plus_keypoints(model, frame):
    detector, processor, vitpose = model
    result = detector(frame, classes=[0], verbose=False)[0]  # class 0 = person
    if len(result.boxes) == 0:
        return np.zeros((17, 2)), np.zeros(17)

    x1, y1, x2, y2 = result.boxes.xyxy[result.boxes.conf.argmax()].cpu().numpy()
    boxes = [[[x1, y1, x2 - x1, y2 - y1]]]  # one image, one person, COCO format x, y, w, h

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inputs = processor(image, boxes=boxes, return_tensors="pt").to(vitpose.device)
    dataset_index = torch.tensor([0], device=vitpose.device)
    with torch.no_grad():
        outputs = vitpose(**inputs, dataset_index=dataset_index)
    pose = processor.post_process_pose_estimation(outputs, boxes=boxes)[0][0]
    return pose["keypoints"].cpu().numpy(), pose["scores"].cpu().numpy()

def load_sapiens2(name=SAPIENS2, device=DEVICE):
    detector = load_detector()  # person boxes, Sapiens2 is top-down
    processor = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForPoseEstimation.from_pretrained(name, device_map=device)
    return detector, processor, model


def get_sapiens2_keypoints(model, frame):
    detector, processor, sapiens = model
    result = detector(frame, classes=[0], verbose=False)[0]
    if len(result.boxes) == 0:
        return np.zeros((17, 2)), np.zeros(17)

    x1, y1, x2, y2 = result.boxes.xyxy[result.boxes.conf.argmax()].cpu().numpy()
    boxes = [[[x1, y1, x2 - x1, y2 - y1]]]  # COCO format x, y, w, h

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inputs = processor(image, boxes=boxes, return_tensors="pt").to(sapiens.device)
    with torch.inference_mode():
        outputs = sapiens(**inputs)
    pose = processor.post_process_pose_estimation(outputs, boxes=boxes)[0][0]
    keypoints, scores = pose["keypoints"].cpu().numpy(), pose["scores"].cpu().numpy()
    return keypoints[SAPIENS2_TO_COCO], scores[SAPIENS2_TO_COCO]


# name (as data_prepare.POSE_MODELS) -> (load function, keypoint function), for data_prepare.get_points
POSE_MODEL_FUNCTIONS = {
    "rtmpose": (load_rtmpose, get_rtmpose_keypoints),
    "vitpose": (load_vitpose, get_vitpose_keypoints),
    "vitpose_plus": (load_vitpose_plus, get_vitpose_plus_keypoints),
    "sapiens2": (load_sapiens2, get_sapiens2_keypoints),
}
