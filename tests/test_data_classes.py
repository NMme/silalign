import numpy as np
from pyquaternion import Quaternion

from silalign import Box, BinaryMask, Camera, Image, view_points
from conftest import CAM_INTRINSIC, CAM_ROTATION, CAM_TRANSLATION


def make_box():
    return Box(center=[5.0, 13.77, -1.4], size=[1.2, 1.7, 3.6], orientation=Quaternion(axis=[0, 0, 1], angle=0.3),
               label=2, score=0.99, velocity=(0.9, -2.1, 3.333), name="test_box_1",
               token="41544cce-5f62-4835-be75-7b0b36fba249")


def test_box_dict_roundtrip():
    b = make_box()
    b2 = Box.fromdict(b.asdict())
    assert b == b2 and b2.label == 2 and b2.token == b.token


def test_box_corners_and_copy():
    b = make_box()
    c = b.corners()
    assert c.shape == (3, 8)
    assert np.allclose(c.mean(axis=1), b.center)
    b2 = b.copy()
    b2.translate(np.array([1.0, 0, 0]))
    assert not np.allclose(b.center, b2.center)


def test_get_2d_bbox_with_camera_pose():
    box = Box(center=[10.0, 1.0, 0.8], size=[1.8, 4.2, 1.5], orientation=Quaternion(axis=[0, 0, 1], angle=0.6))
    cam = Camera('CAM_FRONT', CAM_TRANSLATION, CAM_ROTATION, CAM_INTRINSIC)
    bb = box.get_2d_bbox(view=cam.intrinsic, cam_pose=cam.get_full_pose_matrix())
    # manual projection
    corners_cam = CAM_ROTATION.rotation_matrix.T @ (box.corners() - CAM_TRANSLATION[:, None])
    uv = view_points(corners_cam, CAM_INTRINSIC, normalize=True)
    assert np.allclose(bb, [uv[0].min(), uv[1].min(), uv[0].max(), uv[1].max()])
    assert np.allclose(box.center, [10.0, 1.0, 0.8])     # box must not be modified


def test_binary_mask():
    data = np.zeros((10, 12, 1), dtype=np.uint8)
    data[2:6, 3:9] = 1
    m = BinaryMask(data)
    assert m.get_2d_bbox() == (3, 2, 8, 5)
    contour = m.get_contours()
    assert contour.shape == (10, 12)
    assert contour.sum() == 2 * 6 + 2 * 2     # border pixels of a 4x6 rectangle
    assert m.get_pil_img().size == (12, 10)


def test_image_size():
    assert Image(np.zeros((7, 5, 3), dtype=np.uint8)).size() == (7, 5)
