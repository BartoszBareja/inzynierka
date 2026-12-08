## Drawing the points from data_prepare.get_points onto the videos, to see how well a pose model finds the joints.

import os

import cv2
import pandas as pd

from coco_class import points_names
from data_prepare import FILES_KINECT_IN
from video_data import preprocess_frame

# skeleton drawn by draw_points_on_videos; left side and right side get different colors (BGR),
# so a model that swaps left and right is visible at once
SKELETON = [
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
]
LEFT_COLOR, RIGHT_COLOR, MIDDLE_COLOR = (255, 160, 0), (0, 160, 255), (200, 200, 200)


def _side_color(a, b):
    if a.startswith("left") and b.startswith("left"):
        return LEFT_COLOR
    if a.startswith("right") and b.startswith("right"):
        return RIGHT_COLOR
    return MIDDLE_COLOR


## points_dir/<video>.csv + videos_dir/<video>.avi -> out_dir/<video>.mp4
## Joints with score >= min_score: filled circle, joined by the skeleton; below it: small red ring.
def draw_points_on_videos(points_dir, out_dir, min_score=0.5, videos_dir=FILES_KINECT_IN):
    os.makedirs(out_dir, exist_ok=True)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for file in sorted(f for f in os.listdir(points_dir) if f.endswith(".csv")):
        name = file[:-4]
        print(f"Drawing points on {name}")

        points = pd.read_csv(f"{points_dir}/{file}").set_index("Frame")
        # get_points mirrors (x -> -x) the recordings walking to the left, back to the image column for drawing
        x_sign = -1 if len(points) and points[f"{points_names[0]}_x"].median() < 0 else 1
        cap = cv2.VideoCapture(f"{videos_dir}/{name}.avi")
        fps = cap.get(cv2.CAP_PROP_FPS)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(f"{out_dir}/{name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # the same preprocessing the models get, the raw infrared frames are almost black
            frame = preprocess_frame(frame, clahe)

            visible = 0
            if i in points.index:
                row = points.loc[i]
                joints = {}
                for n in points_names:
                    if pd.isna(row[f"{n}_x"]) or pd.isna(row[f"{n}_y"]):
                        joints[n] = (0, 0, 0.0)  # weak joint removed by get_points: not drawn
                    else:
                        # files without the score column only keep the confident joints
                        # get_points saves y pointing up (-image row), back to the image row for drawing
                        joints[n] = (int(x_sign * row[f"{n}_x"]), int(-row[f"{n}_y"]), row.get(f"{n}_score", 1.0))

                for a, b in SKELETON:
                    if joints[a][2] >= min_score and joints[b][2] >= min_score:
                        cv2.line(frame, joints[a][:2], joints[b][:2], _side_color(a, b), 2)

                for n, (x, y, score) in joints.items():
                    if score >= min_score:
                        visible += 1
                        cv2.circle(frame, (x, y), 4, _side_color(n, n), -1)
                    elif score > 0:  # score 0 = no person detected, nothing to draw
                        cv2.circle(frame, (x, y), 3, (0, 0, 255), 1)

            cv2.putText(frame, f"frame {i}  joints {visible}/{len(points_names)}", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            writer.write(frame)
            i += 1

        cap.release()
        writer.release()
