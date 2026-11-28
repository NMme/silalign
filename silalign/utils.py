#!/usr/bin/env python
"""
utils.py: collection of various utility functions used throughout the project.
"""

import numpy as np
from pyquaternion import Quaternion
from .data_classes import Box

__author__ = "Niels Maier"


def bilinear_interpolation(values: np.ndarray, position: tuple) -> float:
    """
    2d bilinear interpolation on a regular square
    :param values: <np.ndarray: 4,1> values of the 4 corners
    :param position: <tuple: 2> 2d coordinates to calculate value of
    :return: interpolated value
    """
    u = position[0]
    v = position[1]
    return (1 - u) * (1 - v) * values[0] + (0 + u) * (1 - v) * values[1] + \
           (1 - u) * (0 + v) * values[2] + (0 + u) * (0 + v) * values[3]


def vectorized_bilinear_interpolation(values: np.ndarray, position: np.ndarray) -> np.ndarray:
    """
    2d bilinear interpolation on a regular square in vectorized form for n data points
    :param values: <np.ndarray: n, 4> values of the 4 corners for each data point
    :param position: <tuple: n, 2> 2d coordinates to calculate the value of
    :return: <np.ndarray: n> interpolated value
    """
    u = position[:, 0]
    v = position[:, 1]
    return (1 - u) * (1 - v) * values[:, 0] + (0 + u) * (1 - v) * values[:, 1] + \
           (1 - u) * (0 + v) * values[:, 2] + (0 + u) * (0 + v) * values[:, 3]


def trilinear_interpolation(values: np.ndarray, position: np.ndarray) -> float:
    """
    trilinear interpolation on a regular cube
    :param values: <np.ndarray: 8,1> values of the 8 cube corners
    :param position: <np.ndarray: 3> 3d coordinates inside the cube to interpolate the value for
    :return: interpolated value
    """
    u = position[0]
    v = position[1]
    w = position[2]

    return ((1 - u) * (1 - v) * (1 - w)) * values[0] + ((1 - u) * (1 - v) * (0 + w)) * values[1] + \
           ((1 - u) * (0 + v) * (1 - w)) * values[2] + ((0 + u) * (1 - v) * (1 - w)) * values[3] + \
           ((0 + u) * (1 - v) * (0 + w)) * values[4] + ((1 - u) * (0 + v) * (0 + w)) * values[5] + \
           ((0 + u) * (0 + v) * (1 - w)) * values[6] + ((0 + u) * (0 + v) * (0 + w)) * values[7]


def vectorized_trilinear_interpolation(values: np.ndarray, position: np.ndarray) -> np.ndarray:
    """
    vectorized trilinear interpolation for n data points on regular cubes
    :param values: <np.ndarray: n,8> values of the 8 cube corners for each data point
    :param position: <np.ndarray: n,3> 3d coordinates inside the cube to interpolate the value for
    :return: <np.ndarray: n, dtype=np.float> interpolated values
    """
    u = position[:, 0]
    v = position[:, 1]
    w = position[:, 2]

    return ((1 - u) * (1 - v) * (1 - w)) * values[:, 0] + ((1 - u) * (1 - v) * (0 + w)) * values[:, 1] + \
           ((1 - u) * (0 + v) * (1 - w)) * values[:, 2] + ((0 + u) * (1 - v) * (1 - w)) * values[:, 3] + \
           ((0 + u) * (1 - v) * (0 + w)) * values[:, 4] + ((1 - u) * (0 + v) * (0 + w)) * values[:, 5] + \
           ((0 + u) * (0 + v) * (1 - w)) * values[:, 6] + ((0 + u) * (0 + v) * (0 + w)) * values[:, 7]


def left_generator_multiplication(points: np.ndarray, local_grads: np.ndarray) -> np.ndarray:
    """
    Left-side multiplication of points with SE(3) Generator matrices and a local gradient using numpy
    :param points: <np.ndarray: n,3> points in (x, y, z)
    :param local_grads: <np.ndarray: n,3> local spatial gradients associated with each point
    :return: <np.ndarray: n,6> derivative in the 6 twist coordinates/se(3) tangent space
    """
    # Generator matrices
    num_pts = points.shape[0]
    gen_mat = np.hstack((np.eye(3), np.zeros((3, 3))))
    g = np.tile(gen_mat, (num_pts, 1, 1))
    g[:, 0, 4] = points[:, 2]       # build Generator matrices for each point:
    g[:, 0, 5] = - points[:, 1]     #  [[1, 0, 0, 0, c, -b],
    g[:, 1, 3] = - points[:, 2]     #   [0, 1, 0, -c, 0, a],
    g[:, 1, 5] = points[:, 0]       #   [0, 0, 1, b, -a, 0]]
    g[:, 2, 3] = points[:, 1]
    g[:, 2, 4] = - points[:, 0]
    return np.einsum('...i,...ij->...j', local_grads, g)  # element wise matrix multiplication with broadcasting
           # alternative: np.einsum('Bi,Bij->Bj', local_grads, g)


def pose_point_ise3_derivative(rot_mat: np.ndarray, points: np.ndarray, inverse: bool = False):
    """
    Calculate the derivative of the pose transformation w.r.t. to the translation and so(3) parameters (improper se(3))
    :param rot_mat: <np.ndarray: 3, 3> rotation matrix
    :param points: <np.ndarray: n, 3> n points that are rotated
    :param inverse: <bool> flag if ordinary pose transformation x_o = R_ev^o * x_ev + t_ev^o  (w.r.t. pose_ev^o)
                    or inverse pose transformation x_o = (R_o^ev)^T * x_ev -(R_o^ev)^T * t_o^ev (w.r.t. pose_o^ev)
                    the derivative should be calculated
    :return: <np.ndarray: n, 3, 6> Jacobian/pose-transformation-derivative for each point
    """
    # translation derivative
    if inverse:
        dt = -1 * rot_mat.T   # derivative of t_o^ev is (-R_o^ev)^T
    else:
        dt = np.eye(3)

    # get rotation matrices derivative w.r.t. to euler angles yaw, pitch, roll
    G1, G2, G3 = get_so3_generator_matrices()

    # Transpose derivative if derivative is calculated w.r.t to the inverse pose transformation
    if inverse:
        G1 = G1.T
        G2 = G2.T
        G3 = G3.T

    # calculate jacobians for each quaternion parameter and point
    dw1 = G1.dot(points.T).T
    dw2 = G2.dot(points.T).T
    dw3 = G3.dot(points.T).T

    npts = points.shape[0]
    # construct and return full pose quaternion
    return np.dstack((np.tile(dt.T[0], npts).reshape(npts, 3), np.tile(dt.T[1], npts).reshape(npts, 3),
                      np.tile(dt.T[2], npts).reshape(npts, 3), dw1, dw2, dw3))


def pose_point_euler_derivative(ypr: tuple, points: np.ndarray, inverse: bool = False):
    """
    Calculate the derivative of the pose transformation w.r.t. to the translation and euler angles parameters
    :param ypr: <tuple> euler angles (yaw, pitch, roll)
    :param points: <np.ndarray: n, 3> n points that are rotated
    :param inverse: <bool> flag if ordinary pose transformation x_o = R_ev^o * x_ev + t_ev^o  (w.r.t. pose_ev^o)
                    or inverse pose transformation x_o = (R_o^ev)^T * x_ev -(R_o^ev)^T * t_o^ev (w.r.t. pose_o^ev)
                    the derivative should be calculated
    :return: <np.ndarray: n, 3, 6> Jacobian/pose-transformation-derivative for each point
    """
    # translation derivative
    if inverse:
        dt = -1 * euler_to_rot_matrix(*ypr).T   # derivative of t_o^ev is (-R_o^ev)^T
    else:
        dt = np.eye(3)

    # get rotation matrices derivative w.r.t. to euler angles yaw, pitch, roll
    R_dy, R_dp, R_dr = get_rot_euler_derv(*ypr)

    # Transpose derivative if derivative is calculated w.r.t to the inverse pose transformation
    if inverse:
        R_dy = R_dy.T
        R_dp = R_dp.T
        R_dr = R_dr.T

    # calculate jacobians for each quaternion parameter and point
    dyaw = R_dy.dot(points.T).T
    dpitch = R_dp.dot(points.T).T
    droll = R_dr.dot(points.T).T

    npts = points.shape[0]
    # construct and return full pose quaternion
    return np.dstack((np.tile(dt.T[0], npts).reshape(npts, 3), np.tile(dt.T[1], npts).reshape(npts, 3),
                      np.tile(dt.T[2], npts).reshape(npts, 3), dyaw, dpitch, droll))


def pose_point_quat_derivative(quat: Quaternion, points: np.ndarray, inverse: bool = False):
    """
    Calculate the derivative of the pose transformation w.r.t. to the translation and quaternion parameters
    :param quat: <Quaternion> **unit quaternion** defined through parameters (q0, q1, q2, q3)
    :param points: <np.ndarray: n, 3> n points that are rotated
    :param inverse: <bool> flag if ordinary pose transformation x_o = R_ev^o * x_ev + t_ev^o  (w.r.t. pose_ev^o)
                    or inverse pose transformation x_o = (R_o^ev)^T * x_ev -(R_o^ev)^T * t_o^ev (w.r.t. pose_o^ev)
                    the derivative should be calculated
    :return: <np.ndarray: n, 3, 7> Jacobian/pose-transformation-derivative for each point
    """
    # translation derivative
    if inverse:
        dt = -1 * quat.rotation_matrix.T   # derivative of t_o^ev is (-R_o^ev)^T
    else:
        dt = np.eye(3)

    # get rotation matrices derivative w.r.t. to quaternion parameters q0, q1, q2, q3
    Rq_dq0, Rq_dq1, Rq_dq2, Rq_dq3 = get_rot_quat_derv(quat.q)

    # Transpose derivative if derivative is calculated w.r.t to the inverse pose transformation
    if inverse:
        Rq_dq0 = Rq_dq0.T
        Rq_dq1 = Rq_dq1.T
        Rq_dq2 = Rq_dq2.T
        Rq_dq3 = Rq_dq3.T

    # calculate jacobians for each quaternion parameter and point
    dq0 = Rq_dq0.dot(points.T).T
    dq1 = Rq_dq1.dot(points.T).T
    dq2 = Rq_dq2.dot(points.T).T
    dq3 = Rq_dq3.dot(points.T).T

    npts = points.shape[0]
    # construct and return full pose quaternion
    return np.dstack((np.tile(dt.T[0], npts).reshape(npts, 3), np.tile(dt.T[1], npts).reshape(npts, 3),
                      np.tile(dt.T[2], npts).reshape(npts, 3), dq0, dq1, dq2, dq3))


def get_so3_generator_matrices() -> (np.ndarray, np.ndarray, np.ndarray):
    """
    Get the generators of the so(3) lie algebra -> approximation of rotation matrix derivative after so(3) params
    :return: G1, G2, G3
    """

    # define generator matrices as numpy arrays
    g1 = np.array([[0, 0, 0],
                   [0, 0, -1],
                   [0, 1, 0]], dtype=np.float64)
    g2 = np.array([[0, 0, 1],
                   [0, 0, 0],
                   [-1, 0, 0]], dtype=np.float64)
    g3 = np.array([[0, -1, 0],
                   [1, 0, 0],
                   [0, 0, 0]], dtype=np.float64)
    return g1, g2, g3


def get_rot_quat_derv(quat: tuple) -> (np.ndarray, np.ndarray, np.ndarray, np.ndarray):
    """
    Calculate the derivative of the rotation matrices after the quaternion parameters q0, q1, q2, q3
    :param quat: <array-like: 4> **unit quaternion** parameters (q0, q1, q2, q3)
    :return: <np.ndarray: 3, 3> derivative dR/dq0
             <np.ndarray: 3, 3> derivative dR/dq1
             <np.ndarray: 3, 3> derivative dR/dq2
             <np.ndarray: 3, 3> derivative dR/dq3
    """
    q0, q1, q2, q3 = 2 * np.asarray(quat, dtype=np.float64)
    # find derivative rotation matrices
    Rq_dq0 = np.array([[0, -q3, q2],
                       [q3, 0, -q1],
                       [-q2, q1, 0]])
    Rq_dq1 = np.array([[0, q2, q3],
                       [q2, -2*q1, -q0],
                       [q3, q0, -2*q1]])
    Rq_dq2 = np.array([[-2*q2, q1, q0],
                       [q1, 0, q3],
                       [-q0, q3, -2*q2]])
    Rq_dq3 = np.array([[-2*q3, -q0, q1],
                       [q0, -2*q3, q2],
                       [q1, q2, 0]])
    return Rq_dq0, Rq_dq1, Rq_dq2, Rq_dq3


def get_rot_euler_derv(yaw: float, pitch: float, roll: float) -> (np.ndarray, np.ndarray, np.ndarray):
    """
    Calculate the derivatives of the rotation matrix for given euler angles
    :param yaw: <float> yaw angle in radians
    :param pitch: <float> pitch angle in radians
    :param roll: <float> roll angle in radians
    :return: <np.ndarray: 3, 3> dR/dyaw rotation matrix derivative
             <np.ndarray: 3, 3> dR/dpitch rotation matrix derivative
             <np.ndarray: 3, 3> dR/droll rotation matrix derivative
    """
    # calculate angular functions
    cy = np.cos(yaw)
    sy = np.sin(yaw)
    cp = np.cos(pitch)
    sp = np.sin(pitch)
    cr = np.cos(roll)
    sr = np.sin(roll)

    # calculate derivatives of Rotation matrix
    R_dy = np.array([[-sy*cp, -sp*sr*sy-cr*cy, -sp*sy*cr+sr*cy],
                     [cp*cy, sp*sr*cy-sy*cr, sp*cr*cy+sr*sy],
                     [0, 0, 0]])

    R_dp = np.array([[-sp*cy, sr*cp*cy, cp*cr*cy],
                     [-sp*sy, sr*sy*cp, sy*cp*cr],
                     [-cp, -sp*sr, -sp*cr]])

    R_dr = np.array([[0, sp*cr*cy+sr*sy, -sp*sr*cy+sy*cr],
                     [0, sp*sy*cr-sr*cy, -sp*sr*sy-cr*cy],
                     [0, cp*cr, -sr*cp]])

    return R_dy, R_dp, R_dr


def huber_loss(z: np.ndarray, epsilon: float = 0.1, deriv: bool = False) -> np.ndarray:
    """
    Function implementing huber loss
    :param z: <np.ndarray: n> array values given as f_i**2
    :param epsilon: <float> epsilon parameter
    :param deriv: <bool> flag controlling if derivatives should be calculated
    :return: <np.ndarray: 3, n> huber loss applied and its derivatives
    """
    out_val = np.zeros((3, len(z)))
    mask = z <= epsilon
    out_val[0, mask] = z[mask]
    out_val[0, ~mask] = 2 * z[~mask]**0.5 - epsilon
    if not deriv:
        return out_val
    # calculate 1st and 2nd order derivative
    out_val[1, mask] = 1
    out_val[1, ~mask] = z[~mask]**(-0.5)
    out_val[2, mask] = 0
    out_val[2, ~mask] = -0.5 * z[~mask]**(-1.5)
    return out_val


def euler_to_quaternion(yaw: float, pitch: float, roll: float) -> tuple:
    """
    Function to compute quaternion params w, x, y, z from euler angles (same convention as euler_to_rot_matrix:
    R = Rz(yaw) @ Ry(pitch) @ Rx(roll))
    :param yaw: <float> angle in radians
    :param pitch: <float> angle in radians
    :param roll: <float> angle in radians
    :return: (qw, qx, qy, qz) quaternion params
    """
    cy = np.cos(yaw / 2)
    sy = np.sin(yaw / 2)
    cp = np.cos(pitch / 2)
    sp = np.sin(pitch / 2)
    cr = np.cos(roll / 2)
    sr = np.sin(roll / 2)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    return qw, qx, qy, qz


def euler_to_rot_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """
    Function to compute rotation matrix from euler angles
    :param yaw: <float> angle in radians
    :param pitch: <float> angle in radians
    :param roll: <float> angle in radians
    :return: <np.ndarray: 3, 3> rotation matrix
    """
    cy = np.cos(yaw)
    sy = np.sin(yaw)
    cp = np.cos(pitch)
    sp = np.sin(pitch)
    cr = np.cos(roll)
    sr = np.sin(roll)
    return np.array([[cp*cy, sr*sp*cy - sy*cr, sr*sy + cr*sp*cy],
                     [cp*sy, cr*cy + sy*sp*sr, -sr*cy + cr*sp*sy],
                     [-sp, sr*cp, cr*cp]])


def rotmat_to_euler_angles(R: np.ndarray) -> np.ndarray:
    """
    Return euler angles form from the rotation matrix
    :param R: <np.ndarray: 3, 3> rotation matrix
    :return: <np.ndarray: 3> euler angles in order (yaw, pitch, roll)
    """
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R[2,1] , R[2,2])
        y = np.arctan2(-R[2,0], sy)
        z = np.arctan2(R[1,0], R[0,0])
    else :
        x = np.arctan2(-R[1,2], R[1,1])
        y = np.arctan2(-R[2,0], sy)
        z = 0
    return np.array([z, y, x])


def make_homogenous_matrix(translation: np.ndarray, ypr: tuple) -> np.ndarray:
    """
    Get a homogenous matrix from translation and yaw, pitch, roll angles
    :param translation: <np.ndarray: 1, 3> array of translations
    :param ypr: <tuple> yaw, pitch, roll
    :return: <np.ndarray: 4, 4> homogenous transformation matrix in SE(3)
    """
    mat = np.eye(4)
    R = euler_to_rot_matrix(*ypr).T
    mat[:3, :3] = R
    mat[:3, 3] = translation
    return mat


def match_2d_bbox(det_bbox: tuple, bbox_set: list, min_dist: float = 200) -> int:
    """
    Find best matching bounding box from a list of possible boxes for a given 2d bounding box by center distance
    :param det_bbox: <tuple> 2d bounding box parameters of hypothesis/detection
    :param bbox_set: <list> list of 2d bounding boxes, that are searched for a match
    :param min_dist: <float> Optional -> minimum distance in pixels required for a match
    :return: <int> index of best matching bounding box (return -1 for no match)
    """
    det_bbox_center = (det_bbox[0] + (det_bbox[2] - det_bbox[0])/2, det_bbox[1] + (det_bbox[3] - det_bbox[1])/2)
    match_idx = -1
    best_dist = min_dist   # inital value is threshold
    # iterate to find best matching bbox
    for idx, bbox in enumerate(bbox_set):
        # skip empty arrays
        if not bbox.any():
            continue
        # calculate bounding box center
        bbox_center = (bbox[0] + (bbox[2] - bbox[0])/2, bbox[1] + (bbox[3] - bbox[1])/2)
        # calculate euclidean distance of center boxes
        dist = np.sqrt(np.sum(np.square([bbox_center[0] - det_bbox_center[0], bbox_center[1] - det_bbox_center[1]])))
        if dist < best_dist:
            best_dist = dist
            match_idx = idx

    # return index
    return match_idx


def match_2d_bbox_iou(det_bbox: tuple, bbox_set: list, min_iou_val: float = 0.1) -> int:
    """
    Find best matching bounding box from a list of possible boxes for a given 2d bounding box by intersection-over-union
    :param det_bbox: <tuple> 2d bounding box parameters of hypothesis/detection
    :param bbox_set: <list> list of 2d bounding boxes, that are searched for a match
    :param min_iou_val: <float> Optional -> minimum iou value needed for a successful match
    :return: <int> index of best matching bounding box (return -1 for no match)
    """
    match_idx = -1
    best_iou = min_iou_val  # inital value is threshold for a successful match
    # iterate to find best matching bbox
    for idx, bbox in enumerate(bbox_set):
        if not bbox.any():
            # skip empty arrays
            continue
        # calculate 2d intersection over union
        iou = bb2d_intersection_over_union(det_bbox, bbox)
        # check if better match was found
        if iou > best_iou:
            best_iou = iou
            match_idx = idx

    # return index
    return match_idx


def bb2d_intersection_over_union(boxA: tuple, boxB: tuple) -> float:
    """
    Calculate intersection over union of 2  2D bounding boxes.
    Orginial code taken from https://github.com/meyerjo/iou.py and modified to match python3 function header
    :param boxA: <tuple: 4> 2d bounding box A -> ordered (x_min, y_min, x_max, y_max)
    :param boxB: <tuple: 4> 2d bounding box B -> ordered (x_min, y_min, x_max, y_max)
    :return: <float> intersection over union value
    """
    # determine the (x, y)-coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # compute the area of intersection rectangle
    interArea = max(xB - xA, 0) * max(yB - yA, 0)
    if interArea == 0:
        return 0
    # compute the area of both the prediction and ground-truth
    # rectangles
    boxAArea = abs((boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxBArea = abs((boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    # compute the intersection over union by taking the intersection
    # area and dividing it by the sum of prediction + ground-truth
    # areas - the intersection area
    iou = interArea / float(boxAArea + boxBArea - interArea)

    # return the intersection over union value
    return iou


def _quaternion_distance(q1: Quaternion, q2: Quaternion) -> float:
    """
    Distance of two orientations: arccos(|<q1, q2>|) of the normalised quaternions (q and -q are identified)
    """
    dot = abs(float(np.dot(q1.normalised.q, q2.normalised.q)))
    return float(np.arccos(np.clip(dot, 0.0, 1.0)))


def hypothesis_distance_nuscenes(hypo1: Box, hypo2: Box) -> float:
    """
    Calculate the hypothesis distance according to nuscenes -> euclidean distance of bbox center points
    :param hypo1: <Box> hypothesis 1 represented as 3D bounding box
    :param hypo2: <Box> hypothesis 2 represented as 3D bounding box
    :return: <float> hypothesis distance
    """
    return np.sqrt(np.sum(np.square(np.array(hypo1.center) - np.array(hypo2.center))))


def hypothesis_distance_rotation(hypo1: Box, hypo2: Box) -> float:
    """
    Calculate the hypothesis rotation distance from quaternions
    :param hypo1: <Box> hypothesis 1 represented as 3D bounding box
    :param hypo2: <Box> hypothesis 2 represented as 3D bounding box
    :return: <float> hypothesis distance
    """
    # Orientation distance -> inner product of quaternions + consideration of identificaiton
    return _quaternion_distance(hypo1.orientation, hypo2.orientation)


def hypothesis_distance_se3(hypo1: Box,
                            hypo2: Box,
                            p: int = 2,
                            ct: float=1.0,
                            cq: float=1.0) -> float:
    """
    Calculate the hypothesis distance by combining translation and Quaternion distance measure
    :param hypo1: <Box> hypothesis 1 represented as 3D bounding box
    :param hypo2: <Box> hypothesis 2 represented as 3D bounding box
    :param p: <int> dimension of the metric (similar to Lp-norm)
    :param ct: <float> weight parameter for center distance in combined metric
    :param cq: <float> weight parameter for quaternion distance in combined metric
    :return: <float> hypothesis distance
    """
    # 1. Translation distance -> euclidean distance of bounding box center points
    dist_t = np.sqrt(np.sum(np.square(np.array(hypo1.center) - np.array(hypo2.center))))
    # 2. Orientation distance -> inner product of quaternions + consideration of identificaiton
    dist_q = _quaternion_distance(hypo1.orientation, hypo2.orientation)
    # 3. Cartesian product of metric spaces -> new combined metric space
    dist_se3 = (ct * (dist_t ** p) + cq * (dist_q ** p)) ** (1/p)
    return dist_se3


def hypothesis_distance_se3size(hypo1: Box,
                                hypo2: Box,
                                p: int = 2,
                                ct: float = 1.0,
                                cq: float = 1.0,
                                cs: float = 1.0) -> float:
    """
    Calculate the hypothesis distance by combining translation and Quaternion distance measure
    :param hypo1: <Box> hypothesis 1 represented as 3D bounding box
    :param hypo2: <Box> hypothesis 2 represented as 3D bounding box
    :param p: <int> dimension of the metric (similar to Lp-norm)
    :param ct: <float> weight parameter for center distance in combined metric
    :param cq: <float> weight parameter for quaternion distance in combined metric
    :param cs: <float> weight parameter for bounding box size distance in combined metric
    :return: <float> hypothesis distance
    """
    # 1. Translation distance -> euclidean distance of bounding box center points
    dist_t = np.sqrt(np.sum(np.square(np.array(hypo1.center) - np.array(hypo2.center))))
    # 2. Orientation distance -> inner product of quaternions + consideration of identificaiton
    dist_q = _quaternion_distance(hypo1.orientation, hypo2.orientation)
    # 3. Bbox size distance -> euclidean distance of width,length and height
    dist_s = np.sqrt(np.sum(np.square(np.array(hypo1.wlh) - np.array(hypo2.wlh))))
    # 3. Cartesian product of metric spaces -> new combined metric space
    dist = (ct * (dist_t ** p) + cq * (dist_q ** p) + cs * (dist_s ** p)) ** (1/p)
    return dist
