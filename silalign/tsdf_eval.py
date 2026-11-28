#!/usr/bin/env python
"""
tsdf_eval.py: evaluation of a (truncated) signed distance function stored on a regular voxel grid.

The values are obtained by trilinear interpolation of the 8 surrounding voxel corners. The implementation is written
with differentiable torch operations only, so gradients w.r.t. the query points (and therefore w.r.t. the object pose)
and w.r.t. the grid values (and therefore w.r.t. the shape weights) can be obtained with ``torch.autograd``.
Additionally, the analytic spatial gradient of the interpolated field can be returned directly.
"""

from typing import Optional, Sequence, Tuple

import numpy as np
import torch

__author__ = "Niels Maier"

# value offset that is added to the distance from the object origin for points outside of the voxel grid.
# Points outside of the grid are guaranteed to be outside of the object, the exact value only has to be positive.
OUTSIDE_OFFSET = 3.0


def _safe_norm(x: torch.Tensor) -> torch.Tensor:
    """ euclidean norm along the last dimension that has a finite gradient at 0 """
    return torch.sqrt(torch.sum(x * x, dim=-1) + 1e-12)


def tsdf_lookup(points: torch.Tensor,
                tsdf_grid: torch.Tensor,
                limits: Sequence[float],
                bin_size: Sequence[float],
                return_grad: bool = False) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Evaluate the tsdf grid for many points at once.
    :param points: <torch.Tensor: n, 3> query points in the object/grid coordinate system
    :param tsdf_grid: <torch.Tensor: dx, dy, dz> tsdf voxel grid
    :param limits: <tuple: 6> grid extent as (x_min, x_max, y_min, y_max, z_min, z_max)
    :param bin_size: <tuple: 3> voxel size in each dimension (size_x, size_y, size_z)
    :param return_grad: <bool> additionally return the analytic spatial gradient d tsdf / d point
    :return: <torch.Tensor: n> tsdf values,
             <torch.Tensor: n (bool)> mask of points that lie inside the voxel grid,
             <torch.Tensor: n, 3> spatial gradients (None if return_grad is False)
    """
    dtype = points.dtype
    tsdf_grid = tsdf_grid.to(device=points.device, dtype=dtype)
    dx, dy, dz = tsdf_grid.shape
    lo = torch.tensor([limits[0], limits[2], limits[4]], dtype=dtype, device=points.device)
    bs = torch.tensor([bin_size[0], bin_size[1], bin_size[2]], dtype=dtype, device=points.device)
    dims = torch.tensor([dx, dy, dz], device=points.device)

    # continuous grid coordinates and voxel index of the lower corner
    grid_coords = (points - lo) / bs
    idx = torch.floor(grid_coords.detach()).long()
    inside = torch.all((idx >= 0) & (idx <= dims - 2), dim=1)

    # clamp indices so that the lookup is valid for every point, outside points are overwritten below
    idx = torch.minimum(torch.clamp(idx, min=0), dims - 2)
    u, v, w = (grid_coords - idx.to(dtype)).unbind(dim=1)   # position inside the voxel, in [0, 1] for inside points
    px, py, pz = idx.unbind(dim=1)

    # values of the 8 voxel corners, naming: c<x><y><z>
    c000 = tsdf_grid[px, py, pz]
    c001 = tsdf_grid[px, py, pz + 1]
    c010 = tsdf_grid[px, py + 1, pz]
    c100 = tsdf_grid[px + 1, py, pz]
    c101 = tsdf_grid[px + 1, py, pz + 1]
    c011 = tsdf_grid[px, py + 1, pz + 1]
    c110 = tsdf_grid[px + 1, py + 1, pz]
    c111 = tsdf_grid[px + 1, py + 1, pz + 1]

    # trilinear interpolation
    c00 = c000 * (1 - u) + c100 * u
    c01 = c001 * (1 - u) + c101 * u
    c10 = c010 * (1 - u) + c110 * u
    c11 = c011 * (1 - u) + c111 * u
    c0 = c00 * (1 - v) + c10 * v
    c1 = c01 * (1 - v) + c11 * v
    interp = c0 * (1 - w) + c1 * w

    # points outside of the grid: positive value growing with the distance to the object origin
    outside_val = _safe_norm(points) + OUTSIDE_OFFSET
    values = torch.where(inside, interp, outside_val)

    grad = None
    if return_grad:
        # partial derivatives of the trilinear interpolation, scaled from voxel to metric units
        d_u = ((c100 - c000) * (1 - v) * (1 - w) + (c110 - c010) * v * (1 - w) +
               (c101 - c001) * (1 - v) * w + (c111 - c011) * v * w) / bs[0]
        d_v = ((c010 - c000) * (1 - u) * (1 - w) + (c110 - c100) * u * (1 - w) +
               (c011 - c001) * (1 - u) * w + (c111 - c101) * u * w) / bs[1]
        d_w = ((c001 - c000) * (1 - u) * (1 - v) + (c101 - c100) * u * (1 - v) +
               (c011 - c010) * (1 - u) * v + (c111 - c110) * u * v) / bs[2]
        grad_inside = torch.stack((d_u, d_v, d_w), dim=1)
        grad_outside = points / _safe_norm(points)[:, None]
        grad = torch.where(inside[:, None], grad_inside, grad_outside)

    return values, inside, grad


def multi_point_tsdf_calc_torch(points: torch.Tensor,
                                tsdf_grid: torch.Tensor,
                                limits: Sequence[float],
                                bin_size: Sequence[float],
                                device: Optional[torch.device] = None,
                                return_grad: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Torch implementation of the tsdf evaluation, supports evaluation on the gpu and autograd.
    :param points: <torch.Tensor: n, 3> query points in the object/grid coordinate system
    :param tsdf_grid: <torch.Tensor: dx, dy, dz> tsdf voxel grid
    :param limits: <tuple: 6> grid extent as (x_min, x_max, y_min, y_max, z_min, z_max)
    :param bin_size: <tuple: 3> voxel size in each dimension (size_x, size_y, size_z)
    :param device: <torch.device> device to evaluate on (default: device of points)
    :param return_grad: <bool> additionally return the analytic spatial gradient
    :return: <torch.Tensor: n> tsdf values, <torch.Tensor: n, 3> spatial gradients (None if return_grad is False)
    """
    if device is not None:
        points = points.to(device)
    values, _, grad = tsdf_lookup(points, tsdf_grid, limits, bin_size, return_grad=return_grad)
    return values, grad


def multi_point_tsdf_calc(points: np.ndarray,
                          tsdf_grid: np.ndarray,
                          limits: Sequence[float],
                          bin_size: Sequence[float],
                          return_grad: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Numpy interface of the tsdf evaluation (computed in float64 with torch on the cpu).
    :param points: <np.ndarray: n, 3> query points in the object/grid coordinate system
    :param tsdf_grid: <np.ndarray: dx, dy, dz> tsdf voxel grid
    :param limits: <tuple: 6> grid extent as (x_min, x_max, y_min, y_max, z_min, z_max)
    :param bin_size: <tuple: 3> voxel size in each dimension (size_x, size_y, size_z)
    :param return_grad: <bool> additionally return the analytic spatial gradient
    :return: <np.ndarray: n> tsdf values, <np.ndarray: n, 3> spatial gradients (None if return_grad is False)
    """
    pts = torch.as_tensor(np.asarray(points, dtype=np.float64))
    grid = torch.as_tensor(np.asarray(tsdf_grid, dtype=np.float64))
    values, _, grad = tsdf_lookup(pts, grid, limits, bin_size, return_grad=return_grad)
    return values.numpy(), (grad.numpy() if grad is not None else None)
