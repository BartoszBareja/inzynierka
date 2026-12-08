import math
import warnings
import numpy as np

import pandas as pd

from plane_test import get_projected_point_from_angle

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

    def get_all_distances_from_frame(self):
        return get_all_distances(self.joints)


def normalize_proportions(distances):
    # distances: (rows, 10) in the order of proportions -> every segment divided by the torso length of its row,
    # (mean of left and right torso, or the one that exists), so kinect pixels and mocap meters are comparable;
    # the torso is the longest and most stable segment, and does not change with the arm and leg movement
    names = list(proportions.keys())
    torso = distances[:, [names.index("left_torso"), names.index("right_torso")]]
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "Mean of empty slice" when both torsos are nan
        scale = np.nanmean(np.where(torso > 0, torso, np.nan), axis=1, keepdims=True)  # both missing -> nan
        return distances / scale


def get_angles_and_proportions_from_points(filename, out_name=None, angle_deg=(0,), min_keypoints=8, min_score=0.5,
                                           normalize=True):
    # points file -> [2 first columns, 8 angles, 10 proportions] file, out_name=None overwrites filename
    # the 2 first columns are copied as they are, with their names: Frame, Time for the points files,
    # Cycle, Percent for the cycle files (data_prepare.get_all_cycles)
    # normalize=True: proportions are divided by the torso length (normalize_proportions)
    # 2D: <joint>_x, <joint>_y (and optionally <joint>_score) columns from data_prepare.get_points (Kinect),
    #     frames with fewer than min_keypoints joints above min_score are skipped,
    #     segments with a joint below min_score get nan
    # 3D: <marker>_X, <marker>_Y, <marker>_Z columns from mocap_data.trim_file (MoCap),
    #     projected onto the plane of every angle in angle_deg (one row per angle, 0 = side view, see plane_test),
    #     angle_deg=None: angles and distances in 3D
    with open(filename, "r") as f:
        lines = f.readlines()  # read everything first, so out_name can be the same file
    header = lines[0].strip().split(",")
    id_columns = header[:2]  # Frame, Time or Cycle, Percent

    rows = []
    if any(column.endswith("_x") for column in header):
        data = pd.read_csv(filename)
        for _, row in data.iterrows():
            keypoints = np.array([[row[f"{n}_x"], row[f"{n}_y"]] for n in points_names])
            if f"{points_names[0]}_score" in data.columns:
                scores = np.array([row[f"{n}_score"] for n in points_names])
            else:
                # files without scores (get_points already put nan in place of the weak joints):
                # a joint that exists counts as confident, a nan one as missing
                scores = np.where(np.isnan(keypoints[:, 0]), 0.0, 1.0)
            # CocoPoseFrame takes the 17 COCO keypoints and drops the first 5 (head)
            pose = CocoPoseFrame(np.vstack([np.zeros((5, 2)), keypoints]), np.concatenate([np.zeros(5), scores]))

            frame_angles = pose.get_all_angles_from_frame(min_keypoints, min_score)
            if frame_angles is None:
                continue
            rows.append([row[id_columns[0]], row[id_columns[1]]] + frame_angles
                        + pose.get_all_distances_from_frame(min_keypoints, min_score))
    elif any(column.endswith("_Z") for column in header):
        for line in lines[1:]:
            if not line.strip():
                continue
            pose = CocoPose3D(line, lines[0])
            frame_time = [float(x) for x in line.strip().split(",")[:2]]
            if angle_deg is None:
                rows.append(frame_time + pose.get_all_angles_from_frame() + pose.get_all_distances_from_frame())
            else:
                for a in angle_deg:
                    rows.append(frame_time + pose.get_all_angles_from_frame_2d(a)
                                + pose.get_all_distances_from_frame_2d(a))
    else:
        raise ValueError(f"{filename}: no _x/_y/_score (2D) or _X/_Y/_Z (3D) columns")

    labels = id_columns + list(angles.keys()) + list(proportions.keys())
    rows = np.array(rows, dtype=float).reshape(-1, len(labels))
    if normalize:
        rows[:, 2 + len(angles):] = normalize_proportions(rows[:, 2 + len(angles):])

    np.savetxt(
        out_name or filename,
        rows,
        delimiter=",",
        fmt="%s",
        header=",".join(labels),
        comments="",
    )