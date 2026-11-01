import numpy as np

def get_normal_vector_from_angle(angle_deg):
    a = np.radians(angle_deg)
    return np.array([np.sin(a), 0.0, np.cos(a)])


def get_projected_point_from_angle(angle_deg, point):
    n = get_normal_vector_from_angle(angle_deg)
    n = n / np.linalg.norm(n)
    p = np.asarray(point, dtype=float)
    p0 = np.asarray((0.0, 0.0, 0.0), dtype=float)
    return p - np.dot(p - p0, n) * n

def get_projected_frame(angle_deg, points):
    frame = []
    for point in points:
        frame.append(get_projected_point_from_angle(angle_deg, point))
    return frame