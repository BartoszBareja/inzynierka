import numpy as np

## Views of the mocap 3D points (Y = vertical, the walk goes along Z), angle_deg = rotation of the view about Y:
##   0 deg  = side view, like the Kinect camera (the camera looks along X and sees Z, Y),
##   +-30 deg = the camera turned by that angle, to match the real angle of the Kinect.
## All planes go through (0, 0, 0): where the plane is does not matter, only the direction of the view.


def get_normal_vector_from_angle(angle_deg):
    # direction the camera looks along: 0 deg -> (1, 0, 0) = along X, perpendicular to the walk
    a = np.radians(angle_deg)
    return np.array([np.cos(a), 0.0, np.sin(a)])


def get_horizontal_vector_from_angle(angle_deg):
    # horizontal axis of the image, perpendicular to the normal and to Y: 0 deg -> (0, 0, 1) = along the walk
    a = np.radians(angle_deg)
    return np.array([-np.sin(a), 0.0, np.cos(a)])


def get_projected_point_from_angle(angle_deg, point):
    # point -> the same point projected onto the plane, still 3D (enough for angles and distances)
    n = get_normal_vector_from_angle(angle_deg)
    p = np.asarray(point, dtype=float)
    return p - np.dot(p, n) * n


def get_2d_point_from_angle(angle_deg, points):
    # points (..., 3) -> (..., 2) image coordinates of the view: (horizontal, Y up);
    # the same distances as get_projected_point_from_angle, but 2 numbers instead of 3
    p = np.asarray(points, dtype=float)
    return np.stack([p @ get_horizontal_vector_from_angle(angle_deg), p[..., 1]], axis=-1)


def get_2d_point_perspective(points, camera, focal=580.0, center=(320.0, 240.0)):
    # points (..., 3) -> (..., 2) as seen by a pinhole camera (perspective, like the Kinect), in the format of
    # data_prepare.get_points: x = image column, y = -image row (pointing up);
    # camera = (X, Y, Z) of the camera, looking along +X: from the side of the walk along +Z, which goes to the
    # right of the image; focal and center in pixels (Kinect v1 IR camera: ~580 px, 640 x 480 image)
    p = np.asarray(points, dtype=float) - np.asarray(camera, dtype=float)
    depth = p[..., 0]
    column = center[0] + focal * p[..., 2] / depth
    row = center[1] - focal * p[..., 1] / depth
    return np.stack([column, -row], axis=-1)


def get_2d_point_perspective_from_angle(angle_deg, points, target, distance=2.6, height=1.0, focal=580.0):
    # points (..., 3) -> (..., 2) as seen by a pinhole camera (perspective, like the Kinect) turned by angle_deg like
    # get_2d_point_from_angle (0 deg: looking along +X, perpendicular to the walk along Z), looking horizontally at
    # target = (X, Z) on the floor plan (e.g. the middle of the walk), from distance metres away, height metres above
    # the floor (Y = 0); -> (horizontal, Y up) in pixels of the focal length (the scale does not matter for the angles
    # and the segments divided by the torso, only the perspective does)
    n, h = get_normal_vector_from_angle(angle_deg), get_horizontal_vector_from_angle(angle_deg)
    camera = np.array([target[0], height, target[1]]) - distance * n
    p = np.asarray(points, dtype=float) - camera
    depth = p @ n
    return np.stack([focal * (p @ h) / depth, focal * p[..., 1] / depth], axis=-1)


def get_projected_frame(angle_deg, points):
    frame = []
    for point in points:
        frame.append(get_projected_point_from_angle(angle_deg, point))
    return frame
