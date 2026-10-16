import math

class CocoPoseFrame:

    points_names = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]

    left_elbow_angle = [0, 2, 4]
    right_elbow_angle = [1, 3, 5]

    left_shoulder_angle = [2, 4, 8]
    right_shoulder_angle = [3, 5, 9]

    left_hip_angle = [0, 6, 8]
    right_hip_angle = [1, 7, 9]

    left_knee_angle = [6, 8, 10]
    right_knee_angle = [7, 9, 11]

    joints = {"left_elbow_angle": left_elbow_angle,
              "right_elbow_angle": right_elbow_angle,
              "left_shoulder_angle": left_shoulder_angle,
              "right_shoulder_angle": right_shoulder_angle,
              "left_hip_angle": left_hip_angle,
              "right_hip_angle": right_hip_angle,
              "left_knee_angle": left_knee_angle,
              "right_knee_angle": right_knee_angle,}

    def __init__(self, keypoints, scores):
        self.scores = scores[5:17]
        self.points = keypoints[5:17]

    def get_points(self):
        for i in range(len(self.points)):
            print(self.points_names[i])
            print(self.points[i])
            print(self.scores[i])

    def get_angle(self, point1, point2, point3):
        base = math.sqrt(math.pow(point3[0] - point1[0], 2) + math.pow(point3[1] - point1[1], 2))
        arm1 = math.sqrt(math.pow(point2[0] - point1[0], 2) + math.pow(point2[1] - point1[1], 2))
        arm2 = math.sqrt(math.pow(point3[0] - point2[0], 2) + math.pow(point3[1] - point2[1], 2))

        rad_A = math.acos((arm1 ** 2 + arm2 ** 2 - base ** 2) / (2 * arm1 * arm2))

        return math.degrees(rad_A)

    def get_all_angles_from_frame(self):
        angles = []
        for key, value in self.joints.items():
            print(key)
            print(value)
            angle = self.get_angle(self.points[value[0]], self.points[value[1]], self.points[value[2]])
            print(f"Angle for: {key} is {angle}")
            angles.append(angle)
        return angles


