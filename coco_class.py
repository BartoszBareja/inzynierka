import math
import numpy as np

import pandas as pd

from video_test.plane_test import get_projected_point_from_angle

points_names = [
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    ]

# segment: [start keypoint, end keypoint], names from points_names
proportions = {
    "left_tibia" : ["left_knee", "left_ankle"],
    "left_thigh": ["left_hip", "left_knee"],
    "left_torso": ["left_shoulder", "left_hip"],
    "left_arm": ["left_shoulder", "left_elbow"],
    "left_hand": ["left_elbow", "left_wrist"],
    "right_tibia" : ["right_knee", "right_ankle"],
    "right_thigh": ["right_hip", "right_knee"],
    "right_torso": ["right_shoulder", "right_hip"],
    "right_arm": ["right_shoulder", "right_elbow"],
    "right_hand": ["right_elbow", "right_wrist"],
}

# angle: [first keypoint, vertex, last keypoint], names from points_names
angles = {
    "left_elbow_angle": ["left_shoulder", "left_elbow", "left_wrist"],
    "right_elbow_angle": ["right_shoulder", "right_elbow", "right_wrist"],
    "left_shoulder_angle": ["left_elbow", "left_shoulder", "left_hip"],
    "right_shoulder_angle": ["right_elbow", "right_shoulder", "right_hip"],
    "left_hip_angle": ["left_shoulder", "left_hip", "left_knee"],
    "right_hip_angle": ["right_shoulder", "right_hip", "right_knee"],
    "left_knee_angle": ["left_hip", "left_knee", "left_ankle"],
    "right_knee_angle": ["right_hip", "right_knee", "right_ankle"],
}

# mocap marker names that differ from points_names (hand marker instead of wrist, foot marker instead of ankle)
mocap_names = {
    "left_wrist": "left_hand",
    "right_wrist": "right_hand",
    "left_ankle": "left_foot",
    "right_ankle": "right_foot",
}

def get_windows_from_angles(filename, out_name, windows_size, step):
    data = pd.read_csv(filename)
    angle_names = list(data.columns[2:])

    # rows of one frame are repeated once per projection angle
    projections = (data["Frame"] == data["Frame"].iloc[0]).sum()

    out = []
    for p in range(projections):
        projection = data.iloc[p::projections]
        values = projection[angle_names].to_numpy()

        for start in range(0, len(projection) - windows_size + 1, step):
            window = values[start:start + windows_size]
            row = [projection["Frame"].iloc[start], projection["Time"].iloc[start]]
            for column in range(len(angle_names)):
                angle = window[:, column]
                row += [np.mean(angle), np.std(angle), np.quantile(angle, 0.25), np.quantile(angle, 0.50), np.quantile(angle, 0.75)]
            out.append(row)

    labels = ["Frame", "Time"]
    for name in angle_names:
        labels += [f"{name}_mean", f"{name}_std", f"{name}_q25", f"{name}_q50", f"{name}_q75"]

    np.savetxt(
        out_name,
        np.array(out),
        delimiter=",",
        fmt="%s",
        header=",".join(labels),
        comments="",
    )

def get_distance_between_points(p1, p2):
    if len(p1) == 2:
        return math.sqrt(
            math.pow(p1[0] - p2[0], 2)
            + math.pow(p1[1] - p2[1], 2)
        )
    else:
        return math.sqrt(
            math.pow(p1[0] - p2[0], 2)
            + math.pow(p1[1] - p2[1], 2)
            + math.pow(p1[2] - p2[2], 2)
        )

# joints: dict by points_names, like self.joints in CocoPoseFrame and CocoPose3D
def get_all_distances(joints):
    props_out = []
    for prop in proportions.values():
        props_out.append(get_distance_between_points(joints[prop[0]], joints[prop[1]]))
    return props_out

class CocoPoseFrame:
    def __init__(self, keypoints, scores):
        self.scores = scores[5:17]
        self.joints = dict(zip(points_names, keypoints[5:17]))

    def get_points(self):
        for i, name in enumerate(points_names):
            print(name)
            print(self.joints[name])
            print(self.scores[i])

    @staticmethod
    def get_angle_labels():
        return angles.keys()

    @staticmethod
    def get_angle(point1, point2, point3):
        base = math.sqrt(
            math.pow(point3[0] - point1[0], 2) + math.pow(point3[1] - point1[1], 2)
        )
        arm1 = math.sqrt(
            math.pow(point2[0] - point1[0], 2) + math.pow(point2[1] - point1[1], 2)
        )
        arm2 = math.sqrt(
            math.pow(point3[0] - point2[0], 2) + math.pow(point3[1] - point2[1], 2)
        )

        if arm1 == 0 or arm2 == 0:
            return math.nan

        cos_A = (arm1**2 + arm2**2 - base**2) / (2 * arm1 * arm2)
        rad_A = math.acos(max(-1.0, min(1.0, cos_A)))

        return math.degrees(rad_A)

    def get_all_angles_from_frame(self, min_keypoints, min_score=0.5):
        if (self.scores > min_score).sum() < min_keypoints:
            return None

        frame_angles = []
        for key, value in angles.items():
            angle = self.get_angle(
                self.joints[value[0]], self.joints[value[1]], self.joints[value[2]]
            )
            frame_angles.append(angle)
        return frame_angles

    def get_all_distances_from_frame(self, min_keypoints, min_score=0.5):
        if (self.scores > min_score).sum() < min_keypoints:
            return None

        scores = dict(zip(points_names, self.scores))

        distances = []
        for prop in proportions.values():
            # segment is missing if one of its keypoints is not confident enough
            if scores[prop[0]] < min_score or scores[prop[1]] < min_score:
                distances.append(math.nan)
            else:
                distances.append(get_distance_between_points(self.joints[prop[0]], self.joints[prop[1]]))
        return distances


class CocoPose3D:
    def __init__(self, points: str, header: str):
        self.points = points.strip().split(",")[2:]
        self.header = header.strip().split(",")[2:]
        self.joints = {}

        count = 0
        while count < len(self.points):
            tmp = [
                float(self.points[count]),
                float(self.points[count + 1]),
                float(self.points[count + 2]),
            ]
            self.joints[self.header[count][:-2]] = tmp
            count += 3

        new_joints = {}

        # stored under points_names, so the shared angles and proportions tables work for mocap too
        for point in points_names:
            new_joints[point] = self.joints[mocap_names.get(point, point)]

        self.joints = new_joints

    def get_joints(self):
        return self.joints

    @staticmethod
    def get_angle_labels():
        return angles.keys()

    def get_angle(self, p1, p2, p3):
        ba = np.array(p1) - np.array(p2)
        bc = np.array(p3) - np.array(p2)

        dot_product = np.dot(ba, bc)
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)

        cos_theta = dot_product / (norm_ba * norm_bc)

        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        angle_radians = np.arccos(cos_theta)
        angle_degrees = np.degrees(angle_radians)

        return angle_degrees

    def get_all_angles_from_frame(self):
        frame_angles = []
        for key, value in angles.items():
            angle = self.get_angle(
                self.joints[value[0]], self.joints[value[1]], self.joints[value[2]]
            )
            frame_angles.append(angle)
        return frame_angles

    def get_all_angles_from_frame_2d(self, angle_deg):
        projected = {}
        for name, point in self.joints.items():
            projected[name] = get_projected_point_from_angle(angle_deg, point)

        frame_angles = []
        for key, value in angles.items():
            angle = self.get_angle(
                projected[value[0]], projected[value[1]], projected[value[2]]
            )
            frame_angles.append(angle)
        return frame_angles

    def get_all_distances_from_frame_2d(self, angle_deg):
        projected = {}
        for name, point in self.joints.items():
            projected[name] = get_projected_point_from_angle(angle_deg, point)

        return get_all_distances(projected)