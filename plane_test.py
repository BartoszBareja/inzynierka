import numpy as np

def get_normal_vector_from_angle(angle_deg):
    a = np.radians(angle_deg)
    return np.array([np.sin(a), 0.0, np.cos(a)])

def get_projected_point_from_angle(angle_deg, point, plane_point=(0.0, 0.0, 0.0)):
    n = get_normal_vector_from_angle(angle_deg)
    n = n / np.linalg.norm(n)
    p = np.asarray(point, dtype=float)
    p0 = np.asarray(plane_point, dtype=float)
    return p - np.dot(p - p0, n) * n

p = np.array([2.0, 2.0, 0.0])
print(get_normal_vector_from_angle(30))
print(get_projected_point_from_angle(30, p))