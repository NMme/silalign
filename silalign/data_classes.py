#!/usr/bin/env python
"""
data_classes.py: different data classes used throughout the project.
"""

import copy
from typing import Any, List, Optional, Tuple

import numpy as np
from PIL import Image as PILImage
from pyquaternion import Quaternion

__author__ = "Niels Maier"


### 3rd Party data classes & utility functions

def view_points(points: np.ndarray, view: np.ndarray, normalize: bool) -> np.ndarray:
    """
    Function taken from nuScenes dev-kit (https://github.com/nutonomy/nuscenes-devkit)
    Code written by Oscar Beijbom and Alex Lang, 2018.
    Copyright 2021 Motional
    Licensed under the Apache License, Version 2.0 (the "License"); see:
    http://www.apache.org/licenses/LICENSE-2.0

    This is a helper class that maps 3d points to a 2d plane. It can be used to implement both perspective and
    orthographic projections. It first applies the dot product between the points and the view. By convention,
    the view should be such that the data is projected onto the first 2 axis. It then optionally applies a
    normalization along the third dimension.

    For a perspective projection the view should be a 3x3 camera matrix, and normalize=True
    For an orthographic projection with translation the view is a 3x4 matrix and normalize=False
    For an orthographic projection without translation the view is a 3x3 matrix (optionally 3x4 with last columns
     all zeros) and normalize=False

    :param points: <np.float32: 3, n> Matrix of points, where each point (x, y, z) is along each column.
    :param view: <np.float32: n, n>. Defines an arbitrary projection (n <= 4).
        The projection should be such that the corners are projected onto the first 2 axis.
    :param normalize: Whether to normalize the remaining coordinate (along the third axis).
    :return: <np.float32: 3, n>. Mapped point. If normalize=False, the third coordinate is the height.
    """

    assert view.shape[0] <= 4
    assert view.shape[1] <= 4
    assert points.shape[0] == 3

    viewpad = np.eye(4)
    viewpad[:view.shape[0], :view.shape[1]] = view

    nbr_points = points.shape[1]

    # Do operation in homogenous coordinates.
    points = np.concatenate((points, np.ones((1, nbr_points))))
    points = np.dot(viewpad, points)
    points = points[:3, :]

    if normalize:
        points = points / points[2:3, :].repeat(3, 0).reshape(3, nbr_points)

    return points


class simpleBox:
    """ 
    Simple data class representing a 3d box including, label, score and velocity. 

    Class taken & renamend from nuScenes dev-kit (https://github.com/nutonomy/nuscenes-devkit)
    Code written by Oscar Beijbom, 2018.
    Copyright 2021 Motional
    Licensed under the Apache License, Version 2.0 (the "License"); see:
    http://www.apache.org/licenses/LICENSE-2.0
    
    """

    def __init__(self,
                 center: List[float],
                 size: List[float],
                 orientation: Quaternion,
                 label: int = np.nan,
                 score: float = np.nan,
                 velocity: Tuple = (np.nan, np.nan, np.nan),
                 name: str = None,
                 token: str = None):
        """
        :param center: Center of box given as x, y, z.
        :param size: Size of box in width, length, height.
        :param orientation: Box orientation.
        :param label: Integer label, optional.
        :param score: Classification score, optional.
        :param velocity: Box velocity in x, y, z direction.
        :param name: Box name, optional. Can be used e.g. for denote category name.
        :param token: Unique string identifier from DB.
        """
        assert not np.any(np.isnan(center))
        assert not np.any(np.isnan(size))
        assert len(center) == 3
        assert len(size) == 3
        assert type(orientation) == Quaternion

        self.center = np.array(center)
        self.wlh = np.array(size)
        self.orientation = orientation
        self.label = int(label) if not np.isnan(label) else label
        self.score = float(score) if not np.isnan(score) else score
        self.velocity = np.array(velocity)
        self.name = name
        self.token = token

    def __eq__(self, other):
        center = np.allclose(self.center, other.center)
        wlh = np.allclose(self.wlh, other.wlh)
        orientation = np.allclose(self.orientation.elements, other.orientation.elements)
        label = (self.label == other.label) or (np.isnan(self.label) and np.isnan(other.label))
        score = (self.score == other.score) or (np.isnan(self.score) and np.isnan(other.score))
        vel = (np.allclose(self.velocity, other.velocity) or
               (np.all(np.isnan(self.velocity)) and np.all(np.isnan(other.velocity))))

        return center and wlh and orientation and label and score and vel

    def __repr__(self):
        repr_str = 'label: {}, score: {:.2f}, xyz: [{:.2f}, {:.2f}, {:.2f}], wlh: [{:.2f}, {:.2f}, {:.2f}], ' \
                   'rot axis: [{:.2f}, {:.2f}, {:.2f}], ang(degrees): {:.2f}, ang(rad): {:.2f}, ' \
                   'vel: {:.2f}, {:.2f}, {:.2f}, name: {}, token: {}'

        return repr_str.format(self.label, self.score, self.center[0], self.center[1], self.center[2], self.wlh[0],
                               self.wlh[1], self.wlh[2], self.orientation.axis[0], self.orientation.axis[1],
                               self.orientation.axis[2], self.orientation.degrees, self.orientation.radians,
                               self.velocity[0], self.velocity[1], self.velocity[2], self.name, self.token)

    @property
    def rotation_matrix(self) -> np.ndarray:
        """
        Return a rotation matrix.
        :return: <np.float: 3, 3>. The box's rotation matrix.
        """
        return self.orientation.rotation_matrix

    def translate(self, x: np.ndarray) -> None:
        """
        Applies a translation.
        :param x: <np.float: 3, 1>. Translation in x, y, z direction.
        """
        self.center += x

    def rotate(self, quaternion: Quaternion) -> None:
        """
        Rotates box.
        :param quaternion: Rotation to apply.
        """
        self.center = np.dot(quaternion.rotation_matrix, self.center)
        self.orientation = quaternion * self.orientation
        self.velocity = np.dot(quaternion.rotation_matrix, self.velocity)

    def corners(self, wlh_factor: float = 1.0) -> np.ndarray:
        """
        Returns the bounding box corners.
        :param wlh_factor: Multiply w, l, h by a factor to scale the box.
        :return: <np.float: 3, 8>. First four corners are the ones facing forward.
            The last four are the ones facing backwards.
        """
        w, l, h = self.wlh * wlh_factor

        # 3D bounding box corners. (Convention: x points forward, y to the left, z up.)
        x_corners = l / 2 * np.array([1,  1,  1,  1, -1, -1, -1, -1])
        y_corners = w / 2 * np.array([1, -1, -1,  1,  1, -1, -1,  1])
        z_corners = h / 2 * np.array([1,  1, -1, -1,  1,  1, -1, -1])
        corners = np.vstack((x_corners, y_corners, z_corners))

        # Rotate
        corners = np.dot(self.orientation.rotation_matrix, corners)

        # Translate
        x, y, z = self.center
        corners[0, :] = corners[0, :] + x
        corners[1, :] = corners[1, :] + y
        corners[2, :] = corners[2, :] + z

        return corners

    def bottom_corners(self) -> np.ndarray:
        """
        Returns the four bottom corners.
        :return: <np.float: 3, 4>. Bottom corners. First two face forward, last two face backwards.
        """
        return self.corners()[:, [2, 3, 7, 6]]

    def render_pyplot(self,
                      axis: Any,
                      view: np.ndarray = np.eye(3),
                      normalize: bool = False,
                      colors: Tuple = ('b', 'r', 'k'),
                      linewidth: float = 2) -> None:
        """
        Renders the box in the provided Matplotlib axis.
        :param axis: Axis onto which the box should be drawn.
        :param view: <np.array: 3, 3>. Define a projection in needed (e.g. for drawing projection in an image).
        :param normalize: Whether to normalize the remaining coordinate.
        :param colors: (<Matplotlib.colors>: 3). Valid Matplotlib colors (<str> or normalized RGB tuple) for front,
            back and sides.
        :param linewidth: Width in pixel of the box sides.
        """
        corners = view_points(self.corners(), view, normalize=normalize)[:2, :]

        def draw_rect(selected_corners, color):
            prev = selected_corners[-1]
            for corner in selected_corners:
                axis.plot([prev[0], corner[0]], [prev[1], corner[1]], color=color, linewidth=linewidth)
                prev = corner

        # Draw the sides
        for i in range(4):
            axis.plot([corners.T[i][0], corners.T[i + 4][0]],
                      [corners.T[i][1], corners.T[i + 4][1]],
                      color=colors[2], linewidth=linewidth)

        # Draw front (first 4 corners) and rear (last 4 corners) rectangles(3d)/lines(2d)
        draw_rect(corners.T[:4], colors[0])
        draw_rect(corners.T[4:], colors[1])

        # Draw line indicating the front
        center_bottom_forward = np.mean(corners.T[2:4], axis=0)
        center_bottom = np.mean(corners.T[[2, 3, 7, 6]], axis=0)
        axis.plot([center_bottom[0], center_bottom_forward[0]],
                  [center_bottom[1], center_bottom_forward[1]],
                  color=colors[0], linewidth=linewidth)

    def render_cv2(self,
                   im: np.ndarray,
                   view: np.ndarray = np.eye(3),
                   normalize: bool = False,
                   colors: Tuple = ((0, 0, 255), (255, 0, 0), (155, 155, 155)),
                   linewidth: int = 2) -> None:
        """
        Renders box using OpenCV2.
        :param im: <np.array: width, height, 3>. Image array. Channels are in BGR order.
        :param view: <np.array: 3, 3>. Define a projection if needed (e.g. for drawing projection in an image).
        :param normalize: Whether to normalize the remaining coordinate.
        :param colors: ((R, G, B), (R, G, B), (R, G, B)). Colors for front, side & rear.
        :param linewidth: Linewidth for plot.
        """
        import cv2  # optional dependency, only needed for this method
        corners = view_points(self.corners(), view, normalize=normalize)[:2, :]

        def draw_rect(selected_corners, color):
            prev = selected_corners[-1]
            for corner in selected_corners:
                cv2.line(im,
                         (int(prev[0]), int(prev[1])),
                         (int(corner[0]), int(corner[1])),
                         color, linewidth)
                prev = corner

        # Draw the sides
        for i in range(4):
            cv2.line(im,
                     (int(corners.T[i][0]), int(corners.T[i][1])),
                     (int(corners.T[i + 4][0]), int(corners.T[i + 4][1])),
                     colors[2][::-1], linewidth)

        # Draw front (first 4 corners) and rear (last 4 corners) rectangles(3d)/lines(2d)
        draw_rect(corners.T[:4], colors[0][::-1])
        draw_rect(corners.T[4:], colors[1][::-1])

        # Draw line indicating the front
        center_bottom_forward = np.mean(corners.T[2:4], axis=0)
        center_bottom = np.mean(corners.T[[2, 3, 7, 6]], axis=0)
        cv2.line(im,
                 (int(center_bottom[0]), int(center_bottom[1])),
                 (int(center_bottom_forward[0]), int(center_bottom_forward[1])),
                 colors[0][::-1], linewidth)

    def copy(self) -> 'Box':
        """
        Create a copy of self.
        :return: A copy.
        """
        return copy.deepcopy(self)


### 

class Box(simpleBox):
    """
    Extension of the Box class from nuscenes for additional 3d-bounding boxes
    """

    def get_2d_bbox(self,
                    view: np.ndarray = np.eye(3),
                    cam_pose: Optional[np.ndarray] = None,
                    normalize: bool = True) -> np.ndarray:
        """
        Get the corresponding 2d-bbox from the 3d-box for a given camera (the box itself is not modified)
        :param view: <np.ndarray: 3, 3> camera intrinsic to transform 3d corners to
        :param cam_pose: <np.ndarray: 4, 4> camera pose (camera -> frame of the box). If given, the box is first
                         transformed into the camera frame, otherwise the box is assumed to be in camera coordinates
        :param normalize: <bool> flag to normalize remaining coordinates
        :return: <np.array: 4> 2d bounding box in the format [x_min, y_min, x_max, y_max]
        """
        box = self
        if cam_pose is not None:
            cam_pose = np.asarray(cam_pose)
            box = self.copy()
            box.translate(-cam_pose[:3, 3])
            box.rotate(Quaternion(matrix=cam_pose[:3, :3]).inverse)

        # project corners to image (keep only x & y coordinates)
        corners = view_points(box.corners(), view, normalize=normalize)[:2, :]

        # get the maximum extend of the 2d projection
        x_min = np.min(corners[0])
        x_max = np.max(corners[0])
        y_min = np.min(corners[1])
        y_max = np.max(corners[1])

        # return as format [x_min, y_min, x_max, y_max]
        return np.array([x_min, y_min, x_max, y_max])

    def asdict(self) -> dict:
        """
        Create a dict representing the boundind box object
        :return: <dict> bounding box as dict
        """
        return {'center': self.center.tolist(), 'wlh': self.wlh.tolist(), 'orientation': self.orientation.q.tolist(),
                'label': self.label, 'score': self.score, 'velocity': self.velocity.tolist(), 'name': self.name,
                'token': self.token}

    @staticmethod
    def fromdict(bbox_dict: dict):
        """
        Create a Box object from a dictionary representation of the box
        :param bbox_dict: <dict> dictionary representation of a Box object
        :return: <Box> box object
        """
        new_score = bbox_dict.get('score')
        new_score = 1.0 if new_score is None else new_score
        label = bbox_dict.get('label')
        return Box(center=bbox_dict['center'], size=bbox_dict['wlh'], orientation=Quaternion(*bbox_dict['orientation']),
                   label=np.nan if label is None else label, score=new_score,
                   velocity=bbox_dict.get('velocity', (np.nan, np.nan, np.nan)), name=bbox_dict.get('name'),
                   token=bbox_dict.get('token'))


class Camera:
    """
    Data class for extrinsic and intrinsic camera parameters
    """

    def __init__(self,
                 cam_name: str,
                 translation: Optional[np.ndarray] = None,
                 rotation: Optional[Quaternion] = None,
                 intrinsic: Optional[np.ndarray] = None,
                 imsize: tuple = (1600, 900),
                 cam_token: str = None):
        """
        :param cam_name: <str> name of the camera
        :param translation: <np.ndarray: 3> camera position (camera -> reference frame)
        :param rotation: <Quaternion> camera orientation (camera -> reference frame)
        :param intrinsic: <np.ndarray: 3, 3> camera intrinsic matrix
        :param imsize: <tuple: 2> image (width, height) in pixels
        :param cam_token: <str> optional identifier
        """
        self.cam_name = cam_name
        self.translation = np.zeros(3) if translation is None else np.asarray(translation, dtype=np.float64)
        self.rotation = Quaternion() if rotation is None else rotation
        self.intrinsic = np.eye(3) if intrinsic is None else np.asarray(intrinsic, dtype=np.float64)
        self.imsize = imsize
        self.cam_token = cam_token

    def get_full_pose_matrix(self) -> np.ndarray:
        """
        Put the extrinsic pose parameters (translation & rotation) into a 4x4 pose matrix
        :return: <np.ndarray: 4, 4> pose matrix
        """
        cam_pose = np.eye(4)
        cam_pose[:3, :3] = self.rotation.rotation_matrix
        cam_pose[:3, 3] = self.translation
        return cam_pose

    def get_intrinsic_params(self) -> (float, float, float, float):
        """
        Get the single camera intrinsic parameters from the cameras intrinsic matrix
        :return: <float> x-axis optical center in pixels
                 <float> y-axis optical center in pixels
                 <float> x-axis focal length in pixels
                 <float> y-axis focal length in pixels
        """
        cx = self.intrinsic[0, 2]        # intrinsic matrix is organized as:
        cy = self.intrinsic[1, 2]        # | fx  s   cx |
        fx = self.intrinsic[0, 0]        # | 0   fy  cy |
        fy = self.intrinsic[1, 1]        # | 0   0   1  |
        return cx, cy, fx, fy

    def __repr__(self):
        """
        Print Camera properties
        """
        s = 'cam name: {}; Extrinsic ->  translation: [{:.2f}, {:.2f}, {:.2f}], rot axis: [{:.2f}, {:.2f}, {:.2f}],' \
            ' ang(degrees): {:.2f}, ang(rad): {:.2f}; Intrinsic -> cx: {:.4f}, cy: {:.4f}, fx: {:.4f}, fy: {:.4f};' \
            ' img width: {}, img height: {}, token: {}'
        cx, cy, fx, fy = self.get_intrinsic_params()
        return s.format(self.cam_name, self.translation[0], self.translation[1], self.translation[2],
                        self.rotation.axis[0], self.rotation.axis[1], self.rotation.axis[2], self.rotation.degrees,
                        self.rotation.radians, cx, cy, fx, fy, self.imsize[0], self.imsize[1], self.cam_token)


class Mesh:
    """
    Small structure to store triangular mesh data
    """
    def __init__(self,
                 vertices: np.ndarray,
                 faces: np.ndarray,
                 normals: np.ndarray):
        """
        :param vertices: <np.ndarray: n, 3 (float)> 3d coordinates of all the vertices
        :param faces: <np.ndarray: n, 3 (int)> indices which vertices define a triangle
        :param normals: <np.ndarray: n, 3 (float)> normalized xyz vertex normals
        """
        self.vertices = vertices
        self.faces = faces
        self.normals = normals

    def translate(self, translation: np.ndarray) -> None:
        """
        Translate the xyz-coordinates of all vertices for the given shift
        :param translation: <np.ndarray: 3> shift in x, y and z in meters
        """
        self.vertices = self.vertices + translation

    def rotate(self, rot_matrix: np.ndarray) -> None:
        """
        Rotate mesh
        :param rot_matrix: <np.ndarray: 3, 3>  rotation matrix to apply
        """
        self.vertices = np.dot(rot_matrix, self.vertices.T).T


class Image:
    """
    Data class for Images
    """

    def __init__(self,
                 data: np.ndarray,
                 intrinsic: np.ndarray = np.eye(3)):
        """
        :param data: <np.ndarray: h, w, c> image data as numpy array in format HWC
        :param intrinsic: <np.ndarray: 3, 3> camera intrinsic matrix
        """
        self.data = data
        self.cam_intrinsic = intrinsic

    def nbr_dims(self) -> int:
        """
        Get number of image dimensions/channels
        :return: <int> number of channels
        """
        return self.data.shape[-1]

    def size(self) -> tuple:
        """
        Get image pixel size
        :return: <tuple: h, w> tuple with (height, width)
        """
        return self.data.shape[:2]

    def get_pil_img(self) -> PILImage:
        """
        Get a Pillow Image obejct
        :return: <Image> from Pillow package
        """
        img = None
        if self.nbr_dims() == 3:
            img = PILImage.fromarray(self.data)
        return img


class SegmentationImage(Image):
    """
    Data class for segmentation Images
    """

    def __init__(self,
                 data: np.ndarray,
                 intrinsic: np.ndarray = np.eye(3)):
        super().__init__(data=data, intrinsic=intrinsic)

        # classes and color palates as defined for Cityscapes in mmsegmentation
        self.classes = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light', 'traffic sign',
                        'vegetation', 'terrain', 'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle',
                        'bicycle']
        self.color_palette = 'Cityscapes'

    def filter_seg_image_by_class(self, label: int = 13):
        if label < 0 or label >= len(self.classes):
            raise IndexError('invalid class number given! should be between 0 and %i' % (len(self.classes) - 1))
        return (self.data == label).astype(int)


class BinaryMask(Image):
    """
    Dataclass for Image binary masks
    """
    def __init__(self,
                 data: np.ndarray,
                 intrinsic: np.ndarray = np.eye(3)):
        """
        :param data: <np.ndarray: h, w, c> image data as numpy array in format HWC (only first channel is kept)
        :param intrinsic: <np.ndarray: 3, 3> camera intrinsic matrix
        """
        assert len(data.shape) == 3   # check if image has right format
        super().__init__(data[:, :, [0]], intrinsic)

    def invert_segm_mask(self) -> None:
        self.data = np.invert(self.data)

    def thresh_binary_mask(self, thresh: int = 255) -> None:
        """
        preprocess binary image by inverting the image (for Silhouette Renderer)
        """
        #self.data = ((self.data < thresh) * 255).astype(np.uint8)
        self.data = (self.data < thresh)

    def get_data(self, no_channel: bool = True) -> np.ndarray:
        """
        Getter for image data
        :param no_channel: <bool> flag, if image should be given in format (H,W,C) or (H,W)
        :return: <np.ndarray> image data as numpy array
        """
        data = self.data
        if no_channel:
            data = self.data[:, :, 0]
        return data

    def get_2d_bbox(self) -> tuple:
        """
        get a 2d bounding box from the binary mask in image coordinates
        :return: (x_min, y_min, x_max, y_max) 2d bounding box in image pixel coordinates
        """
        idx = np.where(self.get_data(no_channel=True) > 0)
        if len(idx[0]) == 0:
            raise ValueError("mask is empty")
        x_min = np.min(idx[1])
        x_max = np.max(idx[1])
        y_min = np.min(idx[0])
        y_max = np.max(idx[0])
        return (x_min, y_min, x_max, y_max)

    def get_contours(self) -> np.ndarray:
        """
        Get Contours from the binary image
        :return: <np.ndarray: h, w (bool)> True for foreground pixels that have a background 4-neighbour
                 (pixels at the image border count as having a background neighbour)
        """
        data = self.get_data(no_channel=True).astype(bool)
        padded = np.pad(data, 1, mode='constant', constant_values=False)
        all_neighbours_fg = (padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
        return data & ~all_neighbours_fg

    def get_pil_img(self) -> PILImage:
        """
        Get a Pillow Image object
        :return: <Image> from Pillow package
        """
        return PILImage.fromarray(self.get_data(no_channel=True).astype(bool))
