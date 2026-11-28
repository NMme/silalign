import os

import numpy as np
import pytest
from pyquaternion import Quaternion
from skimage.draw import polygon

from silalign import SDFSilhouetteRenderer, TSDFShapeManifoldLoader, create_synthetic_manifold

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

# nuScenes CAM_FRONT calibration, image scaled down by a factor of 4 to keep the tests fast
SCALE = 0.25
CAM_TRANSLATION = np.array([1.70079118954, 0.0159456324149, 1.51095763913])
CAM_ROTATION = Quaternion([0.4998015430569128, -0.5030316162024876, 0.4997798114386805, -0.49737083824542755])
CAM_INTRINSIC = np.array([[1266.417203046554 * SCALE, 0.0, 816.2670197447984 * SCALE],
                          [0.0, 1266.417203046554 * SCALE, 491.50706579294757 * SCALE],
                          [0.0, 0.0, 1.0]])
IMG_W, IMG_H = 400, 225


@pytest.fixture(scope='session')
def synthetic_manifold():
    return create_synthetic_manifold()


@pytest.fixture(scope='session')
def engelmann_manifold():
    if not os.path.isfile(os.path.join(DATA_DIR, 'meta_data.json')):
        pytest.skip('shape manifold of Engelmann et al. not available in ./data')
    return TSDFShapeManifoldLoader(DATA_DIR).get_manifold()


@pytest.fixture(params=['synthetic', 'engelmann'])
def manifold(request):
    return request.getfixturevalue(request.param + '_manifold')


@pytest.fixture
def renderer():
    return SDFSilhouetteRenderer(CAM_INTRINSIC, CAM_TRANSLATION, CAM_ROTATION, img_width=IMG_W, img_height=IMG_H,
                                 device=None)


def object_pose(yaw: float = 0.6, center=(10.0, 1.0, 0.8)):
    """ asymmetric test pose (object -> ego) """
    return np.array(center, dtype=np.float64), Quaternion(axis=[0, 0, 1], radians=yaw).rotation_matrix


def project_mesh(mesh, center, rotation, down_sample: int = 1) -> np.ndarray:
    """ reference silhouette: rasterize the marching cubes mesh with a plain pinhole projection, shape (h, w) """
    v = mesh.vertices @ rotation.T + center                    # object -> ego
    v_cam = (v - CAM_TRANSLATION) @ CAM_ROTATION.rotation_matrix   # ego -> camera
    uv = v_cam @ CAM_INTRINSIC.T
    uv = uv[:, :2] / uv[:, 2:3]
    mask = np.zeros((IMG_H, IMG_W), dtype=bool)
    for f in mesh.faces:
        rr, cc = polygon(uv[f, 1], uv[f, 0], (IMG_H, IMG_W))
        mask[rr, cc] = True
    return mask[::down_sample, ::down_sample]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))
