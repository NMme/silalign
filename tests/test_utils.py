import numpy as np
from pyquaternion import Quaternion

from silalign import utils as U


def test_euler_conventions_are_consistent():
    ypr = (0.4, -0.3, 0.7)
    R = U.euler_to_rot_matrix(*ypr)
    assert np.allclose(Quaternion(*U.euler_to_quaternion(*ypr)).rotation_matrix, R)
    assert np.allclose(U.rotmat_to_euler_angles(R), ypr)


def test_so3_generators():
    G = U.get_so3_generator_matrices()
    for g in G:
        assert g.shape == (3, 3) and np.allclose(g, -g.T)


def _fd_jacobian(f, x0, eps=1e-6):
    cols = []
    for k in range(len(x0)):
        d = np.zeros(len(x0))
        d[k] = eps
        cols.append((f(x0 + d) - f(x0 - d)) / (2 * eps))
    return np.stack(cols, axis=-1)


def test_pose_point_euler_derivative():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(5, 3))
    ypr = np.array([0.4, -0.3, 0.7])
    for inverse in (False, True):
        J = U.pose_point_euler_derivative(tuple(ypr), pts, inverse=inverse)
        if inverse:
            f = lambda x: (U.euler_to_rot_matrix(*x[3:]).T @ (pts - x[:3]).T).T
        else:
            f = lambda x: (U.euler_to_rot_matrix(*x[3:]) @ pts.T).T + x[:3]
        assert np.allclose(J, _fd_jacobian(f, np.r_[np.zeros(3), ypr]), atol=1e-7)


def test_pose_point_quat_derivative():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(5, 3))
    q = Quaternion(0.3, -0.5, 0.2, 0.6).normalised

    def rot(qq):  # rotation matrix formula of an (unnormalised) quaternion
        w, x, y, z = qq
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    for inverse in (False, True):
        J = U.pose_point_quat_derivative(q, pts, inverse=inverse)
        if inverse:
            f = lambda x: (rot(x[3:]).T @ (pts - x[:3]).T).T
        else:
            f = lambda x: (rot(x[3:]) @ pts.T).T + x[:3]
        assert np.allclose(J, _fd_jacobian(f, np.r_[np.zeros(3), q.q]), atol=1e-7)


def test_left_generator_multiplication():
    rng = np.random.default_rng(2)
    pts, g = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
    out = U.left_generator_multiplication(pts, g)
    assert out.shape == (4, 6)
    assert np.allclose(out[:, :3], g)
    assert np.allclose(out[:, 3:], np.cross(pts, g))


def test_bbox_matching():
    boxes = [np.array([0, 0, 10, 10]), np.array([50, 50, 60, 60]), np.array([48, 52, 61, 59])]
    assert U.match_2d_bbox_iou(np.array([49, 50, 60, 60]), boxes) == 1
    assert U.match_2d_bbox_iou(np.array([200, 200, 210, 210]), boxes) == -1
    assert U.match_2d_bbox(np.array([1, 1, 11, 11]), boxes) == 0
    assert U.bb2d_intersection_over_union((0, 0, 2, 2), (1, 1, 3, 3)) == 1 / 7


def test_quaternion_distance():
    from silalign import Box
    b1 = Box([0, 0, 0], [1, 1, 1], Quaternion(axis=[0, 0, 1], angle=0.2))
    b2 = Box([0, 0, 0], [1, 1, 1], Quaternion(axis=[0, 0, 1], angle=0.5))
    assert np.isclose(U.hypothesis_distance_rotation(b1, b2), 0.15)
    assert U.hypothesis_distance_rotation(b1, b1) == 0.0
