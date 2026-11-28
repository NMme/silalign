#!/usr/bin/env python
"""
tsdf_manifold_handler.py: Utility functions and classes for handling the TSDF shape manifold.
Several classes are defined for loading the TSDF shape manifold from the binary files, interacting with the
manifold, obtaining valid shapes and managing the manifold parameters.

Each shape of the manifold is a linear combination  Phi(z) = amp * V[:, :r] z + Phi_mean  of the principal
components V with the shape weights z (Engelmann et al. [2016]).
"""
import json
import os
from typing import Optional

import numpy as np
import torch
from pyquaternion import Quaternion
from skimage.measure import marching_cubes

from .data_classes import Box, Mesh

__author__ = "Niels Maier"

# amplification of the shape deviation from the mean shape
SHAPE_AMPLIFICATION = 30.0


class TSDFShapeManifoldParams:
    """
    Data-structure to hold relevant parameters of the TSDF shape manifold
    """
    def __init__(self,
                 dx: int = 60,
                 dy: int = 60,
                 dz: int = 40,
                 m: int = 38,
                 r: int = 5,
                 bin_size: tuple = (0.1, 0.1, 0.1),
                 extend: tuple = (-3.0, 3.0, -3.0, 3.0, -2.0, 2.0)):
        """
        :param dx: <int> number of voxels in dimension x
        :param dy: <int> number of voxels in dimension y
        :param dz: <int> number of voxels in dimension z
        :param m: <int> number of training samples
        :param r: <int> dimension of subspace
        :param bin_size: <tuple: 3> voxel sizes in x, y, z
        :param extend: <tuple: 6>  [x_min, x_max, y_min, y_max, z_min, z_max] extend of voxel grid
        """
        assert len(bin_size) == 3, "bin_size needs 3 values"
        assert len(extend) == 6, "extend needs 6 values (x_min, x_max, y_min, y_max, z_min, z_max)"
        self.dx = dx
        self.dy = dy
        self.dz = dz
        self.m = m
        self.r = r
        self.std_bin_size = tuple(float(b) for b in bin_size)
        self.bin_size = self.std_bin_size
        self.extend = tuple(float(e) for e in extend)
        self.center_offset = np.zeros(3)

    def adjust_extend_to_center_offset(self) -> None:
        """
        Adjust the extend of the grid such that the shapes bounding box center (center_offset) is aligned with the
        origin of the object coordinate system
        """
        self.reset_grid_extend_to_origin()
        off = self.center_offset
        e = self.extend
        self.extend = (e[0] - off[0], e[1] - off[0], e[2] - off[1], e[3] - off[1], e[4] - off[2], e[5] - off[2])

    def reset_grid_extend_to_origin(self) -> None:
        """
        Set grid extend to a grid centered at (0, 0, 0)
        """
        l = self.dx * self.bin_size[0]
        w = self.dy * self.bin_size[1]
        h = self.dz * self.bin_size[2]
        self.extend = (-l / 2, l / 2, -w / 2, w / 2, -h / 2, h / 2)


class TSDFShapeManifold:
    """
    Data-structure for the truncated signed distance function shape manifold.
    The object coordinate system has its origin in the center of the shapes axis aligned bounding box.
    """

    def __init__(self,
                 mean: np.ndarray,
                 v: np.ndarray,
                 s: np.ndarray,
                 params: TSDFShapeManifoldParams):
        """
        :param mean: <np.ndarray: dx, dy, dz> mean shape tsdf voxel grid
        :param v: <np.ndarray: p, m> vectors of manifold subspace (p = dx * dy * dz)
        :param s: <np.ndarray: m> singular values
        :param params: <TSDFShapeManifoldParams> parameters of the manifold
        """
        assert mean.shape == (params.dx, params.dy, params.dz), "mean shape does not match grid dimensions"
        assert v.shape[0] == mean.size, "subspace vectors do not match grid size"
        self.mean = mean
        self.v = v
        self.s = s
        self.params = params
        self._weights = np.zeros(self.params.r)
        self._scale = 1.0
        self._torch_cache = {}
        self.mesh = None
        self.update_mesh()

    def _cached_tensors(self, dtype: torch.dtype, device: torch.device) -> (torch.Tensor, torch.Tensor):
        """ torch copies of the subspace matrix and the mean shape, created once per dtype/device """
        key = (dtype, str(device), self.params.r)
        if key not in self._torch_cache:
            v = torch.as_tensor(np.ascontiguousarray(self.v[:, :self.params.r]), dtype=dtype, device=device)
            mean = torch.as_tensor(self.mean.reshape(-1), dtype=dtype, device=device)
            self._torch_cache[key] = (v, mean)
        return self._torch_cache[key]

    def get_grid(self) -> np.ndarray:
        """
        Getter function for the tsdf voxel matrix with the current manifold subspace linear combination
        defined by the weights
        :return: <np.array: dx, dy, dz> tsdf voxel grid
        """
        grid = (np.dot(self.v[:, :self.params.r], self._weights) * SHAPE_AMPLIFICATION +
                self.mean.reshape(-1)).reshape(self.mean.shape)
        return grid * self._scale     # distances scale with the object

    def get_grid_torch(self,
                       weights: Optional[torch.Tensor] = None,
                       dtype: torch.dtype = torch.float32,
                       device: torch.device = torch.device('cpu')) -> torch.Tensor:
        """
        Getter function for the tsdf voxel matrix as torch tensor.
        :param weights: <torch.Tensor: r> optional shape weights, pass a tensor with requires_grad=True to obtain
                        gradients w.r.t. the shape. Defaults to the current weights of the manifold.
        :param dtype: <torch.dtype> dtype of the grid
        :param device: <torch.device> device of the grid
        :return: <torch.tensor: dx, dy, dz> tsdf voxel grid
        """
        v, mean = self._cached_tensors(dtype, device)
        if weights is None:
            weights = torch.as_tensor(self._weights, dtype=dtype, device=device)
        grid = (torch.matmul(v, weights.to(dtype=dtype, device=device)) * SHAPE_AMPLIFICATION + mean)
        return grid.reshape(self.mean.shape) * self._scale

    def update_weights(self, weights: np.ndarray, update_mesh: bool = True) -> None:
        """
        All weight updating should be done through this method -> also updates mesh and grid extend
        """
        weights = np.asarray(weights, dtype=np.float64)
        assert weights.shape == (self.params.r,), "expected %i shape weights" % self.params.r
        self._weights = weights
        if update_mesh:
            self.update_mesh()

    def update_scale(self, scale: float = 1.0) -> None:
        """
        Set the (absolute) scale of the shape
        :param scale: <float> scale value
        """
        assert scale > 0, "scale has to be positive"
        self._scale = float(scale)
        # grid values are scaled in get_grid(), voxel sizes are scaled here
        self.params.bin_size = tuple(np.array(self.params.std_bin_size) * self._scale)
        self.update_mesh()

    def get_weights(self) -> np.ndarray:
        """
        :return: <np.ndarray> manifold shape weights array
        """
        return self._weights

    def get_scale(self) -> float:
        """
        :return: <float> scale value
        """
        return self._scale

    def update_mesh(self) -> None:
        """
        Update internal mesh structure (marching cubes) and re-center the object coordinate system to the
        bounding box center of the current shape
        """
        verts, faces, normals, _ = marching_cubes(self.get_grid(), 0)

        # vertex index coordinates -> metric coordinates of a grid centered at the origin
        verts = (verts - np.array([self.params.dx / 2, self.params.dy / 2, self.params.dz / 2]))
        verts = verts * np.array(self.params.bin_size)

        # adjust bounding box center to origin
        center_offset = (np.max(verts, axis=0) + np.min(verts, axis=0)) / 2
        verts = verts - center_offset

        # update center offset in parameters -> grid extend follows the shape
        self.params.center_offset = center_offset
        self.params.adjust_extend_to_center_offset()

        self.mesh = Mesh(verts, faces, normals)

    def set_random_weights(self, rng: Optional[np.random.Generator] = None) -> None:
        """
        Set the shape weights randomly in [-1, 1]
        """
        rng = np.random.default_rng() if rng is None else rng
        self.update_weights(rng.uniform(-1, 1, self.params.r))

    def get_bbox_dim(self) -> tuple:
        """
        Returns the bounding box dimensions of the current shape
        :return: <tuple: 3> width, length, height of the shape
        """
        verts = self.mesh.vertices
        lwh = np.max(verts, axis=0) - np.min(verts, axis=0)
        return lwh[1], lwh[0], lwh[2]    # return w, l, h order

    def get_bbox(self) -> Box:
        """
        Returns a bounding box for the current shape (in object coordinates)
        :return: <Box> box object for the shape
        """
        verts = self.mesh.vertices
        center = (np.max(verts, axis=0) + np.min(verts, axis=0)) / 2
        w, l, h = self.get_bbox_dim()
        return Box(center=center, size=[w, l, h], orientation=Quaternion(), name='car')


class TSDFShapeManifoldLoader:
    """
    Class to manage loading the truncated signed distance function (tsdf) shape manifold as provided
    by Engelmann et al. [2016].
    """

    def __init__(self,
                 data_root: str,
                 meta_file: str = 'meta_data.json'):
        """
        :param data_root: <str> path to folder with tsdf binary files
        :param meta_file: <str> file name of the .json meta data file inside data_root
        """
        self.data_root = data_root
        self.meta_file = meta_file
        self.manifold = self.load(meta_file)

    def load(self, meta_file: str = 'meta_data.json') -> TSDFShapeManifold:
        """
        Load the manifold using the meta data file if it exists, otherwise use the default file names
        :param meta_file: <str> file name of the .json containing the parameter and meta data
        :return: <TSDFShapeManifold> object containing and handling the TSDF Shapes
        """
        if os.path.isfile(os.path.join(self.data_root, meta_file)):
            return self.load_by_meta_data(meta_file)
        return self.load_directly()

    def load_directly(self,
                      ms_file: str = 'mean_shape.bin',
                      v_file: str = 'V.bin',
                      s_file: str = 'S.bin',
                      dx: int = 60,
                      dy: int = 60,
                      dz: int = 40,
                      m: int = 38,
                      r: int = 5,
                      bin_size: tuple = (0.1, 0.1, 0.1),
                      extend: tuple = (-3.0, 3.0, -3.0, 3.0, -2.0, 2.0)) -> TSDFShapeManifold:
        """
        Load the tsdf-shape matrices from the binary files
        :param ms_file: <str> filename of mean-shape binary
        :param v_file: <str> filename of subspace vectors V binary
        :param s_file: <str> filename of diagonal matrix S binary
        :param dx: <int> number of voxels in dimension x
        :param dy: <int> number of voxels in dimension y
        :param dz: <int> number of voxels in dimension z
        :param m: <int> number of training samples (overwritten by the size of V)
        :param r: <int> dimension of subspace
        :param bin_size: <tuple: 3> voxel sizes in x, y, z
        :param extend: <tuple: 6>  [x_min, x_max, y_min, y_max, z_min, z_max] extend of voxel grid
        :return: <TSDFShapeManifold> object containing and handling the TSDF Shapes
        """
        for f in (ms_file, v_file, s_file):
            if not os.path.isfile(os.path.join(self.data_root, f)):
                raise FileNotFoundError("Shape manifold file '%s' not found in '%s' (see README for how to obtain "
                                        "the data)" % (f, self.data_root))
        mean = read_matrix_from_binary(os.path.join(self.data_root, ms_file)).reshape(dx, dy, dz)
        v = read_matrix_from_binary(os.path.join(self.data_root, v_file))
        s = read_matrix_from_binary(os.path.join(self.data_root, s_file))

        params = TSDFShapeManifoldParams(dx=dx, dy=dy, dz=dz, m=v.shape[1], r=r, bin_size=bin_size, extend=extend)
        return TSDFShapeManifold(mean, v, s, params)

    def load_by_meta_data(self, filename: str = 'meta_data.json') -> TSDFShapeManifold:
        """
        Load shape manifold using the parameters stored in a .json meta data file
        :param filename: <str> filename of the .json containing parameters and metadata
        :return: <TSDFShapeManifold> Manifold object
        """
        with open(os.path.join(self.data_root, filename), 'r') as f:
            meta_data = json.load(f)
        p = meta_data['Params']
        return self.load_directly(ms_file=meta_data['mean-shape'], v_file=meta_data['V'], s_file=meta_data['S'],
                                  dx=p['dx'], dy=p['dy'], dz=p['dz'], m=p['m'], r=p['r'],
                                  bin_size=p['bin_size'], extend=p['extend'])

    def get_manifold(self) -> TSDFShapeManifold:
        """
        :return: <TSDFShapeManifold> object
        """
        return self.manifold


#### utility functions ####
def read_matrix_from_binary(file_pth: str) -> np.ndarray:
    """
    Function reading a matrix from a binary file (16 byte header with the dimensions, then float64 values in
    column-major order)
    :param file_pth: <str> file path to binary file
    :return: <np.ndarray> matrix with dimensions as specified in the binary header
    """
    mat_size = np.fromfile(file_pth, dtype=np.int32, count=4)
    rows = mat_size[0]
    cols = mat_size[2]
    mat = np.fromfile(file_pth, dtype=np.float64, count=rows * cols, offset=16)
    if cols != 1:
        mat = mat.reshape((rows, cols), order='F')  # Matrix is saved column-wise/Fortran-style
    return mat


def create_synthetic_manifold(size_lwh: tuple = (4.2, 1.8, 1.5),
                              rounding: float = 0.3,
                              r: int = 5,
                              dims: tuple = (60, 60, 40),
                              bin_size: tuple = (0.1, 0.1, 0.1),
                              truncation: float = 0.5,
                              seed: int = 0) -> TSDFShapeManifold:
    """
    Create a small synthetic shape manifold (rounded box as mean shape plus smooth random deformation modes).
    Useful for tests and examples when the shape manifold of Engelmann et al. is not available.
    :param size_lwh: <tuple: 3> length (x), width (y), height (z) of the mean shape in meters
    :param rounding: <float> radius of the rounded edges
    :param r: <int> number of deformation modes
    :param dims: <tuple: 3> number of voxels (dx, dy, dz)
    :param bin_size: <tuple: 3> voxel size
    :param truncation: <float> truncation distance of the tsdf
    :param seed: <int> random seed of the deformation modes
    :return: <TSDFShapeManifold> synthetic manifold
    """
    dx, dy, dz = dims
    axes = [(np.arange(d) - d / 2) * b for d, b in zip(dims, bin_size)]
    X, Y, Z = np.meshgrid(*axes, indexing='ij')
    pts = np.stack((X, Y, Z), axis=-1)

    # signed distance of a rounded box
    half = np.array(size_lwh) / 2 - rounding
    q = np.abs(pts) - half
    sdf = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(np.max(q, axis=-1), 0) - rounding
    mean = np.clip(sdf, -truncation, truncation)

    # smooth, low frequency deformation modes (orthogonal columns)
    rng = np.random.default_rng(seed)
    modes = []
    for _ in range(r):
        k = rng.uniform(0.3, 1.0, 3)
        ph = rng.uniform(0, 2 * np.pi, 3)
        modes.append((np.sin(k[0] * X + ph[0]) * np.sin(k[1] * Y + ph[1]) * np.sin(k[2] * Z + ph[2])).ravel())
    v, _ = np.linalg.qr(np.stack(modes, axis=1))
    v = v / np.abs(v).max(axis=0) * 0.15 / SHAPE_AMPLIFICATION   # weight 1 -> up to 15cm surface deformation

    params = TSDFShapeManifoldParams(dx=dx, dy=dy, dz=dz, m=r, r=r, bin_size=bin_size,
                                     extend=(-dx * bin_size[0] / 2, dx * bin_size[0] / 2, -dy * bin_size[1] / 2,
                                             dy * bin_size[1] / 2, -dz * bin_size[2] / 2, dz * bin_size[2] / 2))
    return TSDFShapeManifold(mean, v, np.ones(r), params)
