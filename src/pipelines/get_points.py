import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")

# True: the pose models (and the YOLO detector) on the CPU, the GPU hidden from torch / onnxruntime (much slower);
# must be set before torch is imported
USE_CPU = True
if USE_CPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
# the modules are one folder up (src/), the data two folders up (the project folder): the modules importable from src/,
# every relative path (processed_files/..., func_files/... also in data_prepare) taken from the project folder,
# whatever folder the script is run from; must be set before the project imports
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # src/: the modules
PROJECT = os.path.dirname(SRC)  # the project folder: func_files/, processed_files/ (every relative path)
sys.path.insert(0, SRC)
os.chdir(PROJECT)

from data_prepare import get_points

# mocap once, then the pose models of GET_POINTS_MODELS (from data_prepare.POSE_MODELS: "rtmpose", "vitpose",
# "vitpose_plus", "sapiens2"), one after the other, each into its own folder (processed_files/users_files_kinect_<model>)
GET_POINTS_MODELS = ["sapiens2"]

get_points(GET_POINTS_MODELS, min_score=0.4)
