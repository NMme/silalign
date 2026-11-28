#!/usr/bin/env python
"""
sdf_rendering.py: differentiable silhouette rendering of objects represented by a (truncated) signed distance function.

Conventions
-----------
* ``cam_translation`` / ``cam_orientation`` describe the camera pose in the reference ("ego"/world) frame, i.e.
  ``x_ref = R_cam @ x_cam + t_cam`` (same convention as the ``calibrated_sensor`` records of nuScenes).
  The camera frame is the usual pinhole frame: x to the right, y down, z forward (optical axis).
* ``center`` / ``rotation`` describe the object pose in the reference frame, i.e. ``x_ref = R_obj @ x_obj + c``.
  This is the same convention as ``Box.center`` / ``Box.rotation_matrix``.
* Images are returned as arrays of shape (height, width), indexed ``[row, column]``.

Rendering methods
-----------------
* :meth:`SDFSilhouetteRenderer.render_silhouette` - differentiable projection function (Eq. 4.10 of the thesis,
  a modification of Wang et al. [2020]): points are sampled along every camera ray, the minimal TSDF value
  per ray is passed through a sigmoid. Gradients w.r.t. pose and shape weights are available via torch autograd.
* :meth:`SDFSilhouetteRenderer.render_sdf` - binary silhouette by sphere tracing (fast, not differentiable,
  additionally returns the surface points and the analytic spatial TSDF gradients).
"""

from typing import Optional, Tuple, Union

import numpy as np
import torch
from pyquaternion import Quaternion

from .tsdf_eval import tsdf_lookup
from .tsdf_manifold_handler import TSDFShapeManifold

__author__ = "Niels Maier"

ArrayLike = Union[np.ndarray, torch.Tensor, list, tuple]


class SDFSilhouetteRenderer:
    """
    Differentiable rendering of an object represented as signed distance function (SDF).
    Projection Function is inspired by Wang et al. [2020]: https://vision.in.tum.de/research/vslam/direct-shape
    """

    def __init__(self,
                 cam_intrinsic: np.ndarray,
                 cam_translation: np.ndarray,
                 cam_orientation: Quaternion,
                 img_width: int = 1600,
                 img_height: int = 900,
                 device: Optional[torch.device] = None):
        """
        :param cam_intrinsic: <np.ndarray: 3,3> camera intrinsic matrix
        :param cam_translation: <np.ndarray: 3> camera position in the reference frame
        :param cam_orientation: <Quaternion> camera orientation in the reference frame (camera -> reference)
        :param img_width: <int> image width in pixels
        :param img_height: <int> image height in pixels
        :param device: <torch.device> device to render on (default: cuda if available, else cpu)
        """
        self.intrinsic = np.asarray(cam_intrinsic, dtype=np.float64)
        self.translation = np.asarray(cam_translation, dtype=np.float64)
        self.orientation = cam_orientation
        self.cx, self.cy, self.fx, self.fy = self.get_intrinsic_params_from_matrix(self.intrinsic)

        # extrinsic pose as 4x4 SE(3) matrix (camera -> reference frame)
        self.cam_pose = np.eye(4)
        self.cam_pose[:3, :3] = self.orientation.rotation_matrix
        self.cam_pose[:3, 3] = self.translation

        self.img_width = int(img_width)
        self.img_height = int(img_height)
        self.img_shape = (self.img_height, self.img_width)

        if device is None:
            device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
        self.device = device
        self.dtype = torch.float32

        # camera ray sample points (see create_ray_sample_points)
        self._ray_origin = None
        self._ray_dirs = None
        self._ray_dists = None
        self.ray_sample_mask = None
        self.ray_grid_shape = None
        self.ray_down_sample = None

    # ------------------------------------------------------------------------------------------------------------
    # rays
    # ------------------------------------------------------------------------------------------------------------
    def create_rays(self, down_sample: int = 1) -> (torch.Tensor, torch.Tensor, Tuple[int, int]):
        """
        Create camera rays for every down_sample-th pixel in both image directions
        :param down_sample: <int> use every down_sample-th pixel
        :return: <torch.Tensor: 3> ray origin (camera center) in the reference frame
                 <torch.Tensor: n, 3> normalized ray directions in the reference frame (row major pixel order)
                 <tuple> (rows, cols) of the ray grid
        """
        p_x = torch.arange(0, self.img_width, step=down_sample, dtype=torch.float64)
        p_y = torch.arange(0, self.img_height, step=down_sample, dtype=torch.float64)
        dirs = create_rays(self.fx, self.fy, self.cx, self.cy, p_x, p_y)          # (rows, cols, 3) camera frame
        grid_shape = (dirs.shape[0], dirs.shape[1])
        rot = torch.as_tensor(self.orientation.rotation_matrix, dtype=torch.float64)
        dirs = dirs.reshape(-1, 3) @ rot.T                                         # camera -> reference frame
        origin = torch.as_tensor(self.translation, dtype=torch.float64)
        return origin.to(self.device, self.dtype), dirs.to(self.device, self.dtype), grid_shape

    def create_ray_sample_points(self,
                                 down_sample: int = 16,
                                 step_length: float = 0.1,
                                 max_dist: float = 40,
                                 min_dist: float = 1) -> None:
        """
        Create sample points along the camera rays (stored in the reference frame). They only depend on the camera,
        so they can be reused for every rendering with render_silhouette / render_sdf_from_sample_points.
        :param down_sample: <int> downsample factor for rays -> every x-th pixel in each direction is used
        :param step_length: <float> step length for point sampling along each ray (should be smaller than the
                            thinnest part of the object)
        :param max_dist: <float> maximum distance to cast rays
        :param min_dist: <float> minimum distance from camera origin to cast rays
        """
        origin, dirs, grid_shape = self.create_rays(down_sample)

        # mask of pixels in the full resolution image for which rays exist
        self.ray_sample_mask = torch.zeros(self.img_shape, dtype=torch.bool)
        self.ray_sample_mask[::down_sample, ::down_sample] = True

        num_pts = max(1, int(round((max_dist - min_dist) / step_length)) + 1)
        self._ray_origin = origin
        self._ray_dirs = dirs
        self._ray_dists = torch.linspace(min_dist, max_dist, num_pts, device=self.device, dtype=self.dtype)
        self.ray_grid_shape = grid_shape
        self.ray_down_sample = down_sample

    @property
    def ray_samples(self) -> Optional[torch.Tensor]:
        """
        <torch.Tensor: num_rays, num_samples, 3> all ray sample points in the reference frame (computed on demand)
        """
        if self._ray_dists is None:
            return None
        return (self._ray_dirs[:, None, :] * self._ray_dists[None, :, None] + self._ray_origin).to(self.dtype)

    def _ensure_ray_samples(self) -> None:
        if self._ray_dists is None:
            self.create_ray_sample_points()
        # follow dtype changes of the renderer
        if self._ray_dirs.dtype != self.dtype:
            self._ray_origin = self._ray_origin.to(self.dtype)
            self._ray_dirs = self._ray_dirs.to(self.dtype)
            self._ray_dists = self._ray_dists.to(self.dtype)

    def _argmin_sample_index(self,
                             shape: TSDFShapeManifold,
                             center: torch.Tensor,
                             rotation: torch.Tensor,
                             grid: torch.Tensor,
                             chunk_size: int = 2 ** 21) -> torch.Tensor:
        """
        Index of the ray sample with the minimal tsdf value for every ray (no gradients).
        Only the samples inside the voxel grid are evaluated (ray / box intersection), for rays that miss the grid
        the sample closest to the object origin is selected (minimum of the outside value |x| + offset).
        :return: <torch.Tensor: num_rays (long)> sample index per ray
        """
        ext, bs = shape.params.extend, shape.params.bin_size
        dev, dtype = self.device, self.dtype
        dims = torch.tensor(grid.shape, dtype=dtype, device=dev)
        lo = torch.tensor([ext[0], ext[2], ext[4]], dtype=dtype, device=dev)
        hi = lo + (dims - 1) * torch.tensor(bs, dtype=dtype, device=dev)
        ts = self._ray_dists
        n_s = ts.numel()
        step = (ts[1] - ts[0]) if n_s > 1 else torch.ones((), dtype=dtype, device=dev)

        o = (self._ray_origin - center) @ rotation          # (3,)  ray origin in object frame
        d = self._ray_dirs @ rotation                       # (n, 3)
        n = d.shape[0]

        # default: sample closest to the object origin
        t_close = -(d @ o)
        idx = torch.clamp(torch.round((t_close - ts[0]) / step), 0, n_s - 1).long()

        # ray / box intersection (slab method)
        safe_d = torch.where(d.abs() < 1e-12, torch.full_like(d, 1e-12), d)
        t1, t2 = (lo - o) / safe_d, (hi - o) / safe_d
        t_near = torch.max(torch.minimum(t1, t2), dim=1).values
        t_far = torch.min(torch.maximum(t1, t2), dim=1).values
        i0 = torch.clamp(torch.ceil((t_near - ts[0]) / step), min=0).long()
        i1 = torch.clamp(torch.floor((t_far - ts[0]) / step), max=n_s - 1).long()
        rays = torch.nonzero(i1 >= i0).squeeze(1)
        if rays.numel() == 0:
            return idx

        k_max = int((i1[rays] - i0[rays]).max().item()) + 1
        rays_per_chunk = max(1, chunk_size // k_max)
        offsets = torch.arange(k_max, device=dev)
        for start in range(0, rays.numel(), rays_per_chunk):
            r = rays[start:start + rays_per_chunk]
            cand = i0[r, None] + offsets                                     # (m, k)
            valid = cand <= i1[r, None]
            cand = torch.clamp(cand, max=n_s - 1)
            pts = o + ts[cand][..., None] * d[r, None, :]
            vals, _, _ = tsdf_lookup(pts.reshape(-1, 3), grid, ext, bs)
            vals = torch.where(valid, vals.reshape(cand.shape), torch.full_like(ts[cand], float('inf')))
            idx[r] = torch.gather(cand, 1, vals.argmin(dim=1, keepdim=True)).squeeze(1)
        return idx

    def downsample_to_ray_grid(self, image: np.ndarray) -> np.ndarray:
        """
        Pick the pixels of a full resolution image (h, w, ...) that correspond to the sample rays
        :param image: <np.ndarray: h, w, ...> full resolution image (e.g. segmentation probabilities)
        :return: <np.ndarray: rows, cols, ...> image at ray resolution
        """
        if self._ray_dists is None:
            raise RuntimeError("call create_ray_sample_points() first")
        ds = self.ray_down_sample
        return image[::ds, ::ds]

    # ------------------------------------------------------------------------------------------------------------
    # differentiable rendering
    # ------------------------------------------------------------------------------------------------------------
    def render_silhouette(self,
                          shape: TSDFShapeManifold,
                          center: ArrayLike,
                          rotation: ArrayLike,
                          xi: float = 20.0,
                          weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Differentiable silhouette rendering (projection function pi, Eq. 4.10):
            pi(Phi, p) = sigmoid(-xi * min_{x in X_ray(p)} Phi(x_obj))
        Pixels whose ray passes through the object get values close to 1, all others close to 0.
        Pass torch tensors with requires_grad=True for center, rotation and/or weights to obtain gradients.
        Uses the ray samples of create_ray_sample_points() (created with default values if missing).
        For efficiency the minimum is found in two steps: the arg-min sample of each ray is searched without
        gradients (only samples inside the voxel grid are evaluated), then only this sample is evaluated with
        autograd. Value and gradient are identical to evaluating the minimum over all samples.
        :param shape: <TSDFShapeManifold> shape object
        :param center: <tensor/array: 3> object center in the reference frame
        :param rotation: <tensor/array: 3, 3> object rotation matrix (object -> reference frame),
                         e.g. so3_exp(omega) for an axis angle parametrization
        :param xi: <float> sharpness of the sigmoid (1/m)
        :param weights: <torch.Tensor: r> optional shape weights (default: current weights of the shape)
        :return: <torch.Tensor: rows, cols> rendered silhouette probabilities at ray resolution
        """
        self._ensure_ray_samples()
        center = torch.as_tensor(center, dtype=self.dtype).to(self.device)
        rotation = torch.as_tensor(rotation, dtype=self.dtype).to(self.device)
        grid = shape.get_grid_torch(weights=weights, dtype=self.dtype, device=self.device)

        # 1) arg-min sample per ray (no gradients)
        with torch.no_grad():
            idx = self._argmin_sample_index(shape, center.detach(), rotation.detach(), grid.detach())

        # 2) differentiable evaluation of the selected sample only
        points = self._ray_origin + self._ray_dists[idx, None] * self._ray_dirs     # reference frame, fixed
        eval_points = (points - center) @ rotation                                  # reference -> object frame
        phi_min, _, _ = tsdf_lookup(eval_points, grid, shape.params.extend, shape.params.bin_size)
        return torch.sigmoid(-xi * phi_min).reshape(self.ray_grid_shape)

    def render_sdf_from_sample_points(self,
                                      shape: TSDFShapeManifold,
                                      center: np.ndarray,
                                      rotation: np.ndarray) -> (np.ndarray, np.ndarray, np.ndarray):
        """
        Evaluate the TSDF for all ray sample points created with create_ray_sample_points
        :param shape: <TSDFShapeManifold> shape object
        :param center: <np.ndarray: 3> object center in the reference frame
        :param rotation: <np.ndarray: 3, 3> object rotation matrix (object -> reference frame)
        :return: <np.ndarray: num_rays, num_samples, 3> sample points in the reference frame
                 <np.ndarray: num_rays, num_samples> tsdf values
                 <np.ndarray: num_rays, num_samples, 3> spatial tsdf gradients (object frame)
        """
        self._ensure_ray_samples()
        samples = self.ray_samples
        num_rays, num_samples = samples.shape[:2]
        with torch.no_grad():
            center = torch.as_tensor(center, dtype=self.dtype).to(self.device)
            rotation = torch.as_tensor(rotation, dtype=self.dtype).to(self.device)
            eval_points = (samples.reshape(-1, 3) - center) @ rotation
            sdfs, _, grad = tsdf_lookup(eval_points, shape.get_grid_torch(dtype=self.dtype, device=self.device),
                                        shape.params.extend, shape.params.bin_size, return_grad=True)
        return (samples.cpu().numpy(), sdfs.reshape(num_rays, num_samples).cpu().numpy(),
                grad.reshape(num_rays, num_samples, 3).cpu().numpy())

    # ------------------------------------------------------------------------------------------------------------
    # sphere tracing
    # ------------------------------------------------------------------------------------------------------------
    def render_sdf(self,
                   shape: TSDFShapeManifold,
                   center: np.ndarray,
                   rotation: np.ndarray,
                   down_sample: int = 1,
                   max_steps: int = 100,
                   stop_epsilon: float = 1e-3,
                   max_dist: float = 80.0,
                   min_step: float = 0.01) -> (np.ndarray, np.ndarray, np.ndarray, np.ndarray):
        """
        Render a binary silhouette by sphere tracing the TSDF
        :param shape: <TSDFShapeManifold> shape object
        :param center: <np.ndarray: 3> object center in the reference frame
        :param rotation: <np.ndarray: 3, 3> object rotation matrix (object -> reference frame)
        :param down_sample: <int> trace only every down_sample-th pixel in each direction
        :param max_steps: <int> maximum number of sphere tracing steps
        :param stop_epsilon: <float> a ray hits the object if the tsdf value drops below this value
        :param max_dist: <float> maximum ray length
        :param min_step: <float> minimal step length inside the voxel grid
        :return: <np.ndarray: rows, cols (bool)> silhouette mask
                 <np.ndarray: rows, cols, 3> final ray points in object coordinates
                 <np.ndarray: rows, cols> final tsdf values
                 <np.ndarray: rows, cols, 3> spatial tsdf gradients at the final points (object frame)
        """
        origin, dirs, grid_shape = self.create_rays(down_sample)
        with torch.no_grad():
            hit, points_o, sdf, grad = sphere_trace(origin, dirs, shape,
                                                    torch.as_tensor(center, dtype=self.dtype).to(self.device),
                                                    torch.as_tensor(rotation, dtype=self.dtype).to(self.device),
                                                    max_steps=max_steps, stop_epsilon=stop_epsilon,
                                                    max_dist=max_dist, min_step=min_step)
        rows, cols = grid_shape
        return (hit.reshape(rows, cols).cpu().numpy(), points_o.reshape(rows, cols, 3).cpu().numpy(),
                sdf.reshape(rows, cols).cpu().numpy(), grad.reshape(rows, cols, 3).cpu().numpy())

    def lazy_render_sdf(self,
                        shape: TSDFShapeManifold,
                        center: np.ndarray,
                        rotation: np.ndarray,
                        interpolate: bool = True,
                        down_sample: int = 2) -> (np.ndarray, np.ndarray, np.ndarray, np.ndarray):
        """
        Faster, lower resolution sphere tracing (every down_sample-th pixel), optionally upsampled to the full
        image size by nearest neighbour interpolation.
        :param shape: <TSDFShapeManifold> shape object
        :param center: <np.ndarray: 3> object center in the reference frame
        :param rotation: <np.ndarray: 3, 3> object rotation matrix (object -> reference frame)
        :param interpolate: <bool> upsample the results to full image resolution
        :param down_sample: <int> downsample factor
        :return: same as render_sdf, at full (interpolate=True) or reduced resolution
        """
        results = self.render_sdf(shape, center, rotation, down_sample=down_sample)
        if not interpolate:
            return results
        h, w = self.img_shape
        return tuple(np.repeat(np.repeat(r, down_sample, axis=0), down_sample, axis=1)[:h, :w] for r in results)

    @staticmethod
    def get_intrinsic_params_from_matrix(intrinsic: np.ndarray) -> (float, float, float, float):
        """
        Method that returns the single camera intrinsic parameters from the cameras intrinsic matrix
        :param intrinsic: <np.ndarray: 3, 3> camera intrinsic matrix
        :return: <float> x-axis optical center in pixels
                 <float> y-axis optical center in pixels
                 <float> x-axis focal length in pixels
                 <float> y-axis focal length in pixels
        """
        cx = intrinsic[0, 2]        # intrinsic matrix is organized as:
        cy = intrinsic[1, 2]        # | fx  s   cx |
        fx = intrinsic[0, 0]        # | 0   fy  cy |
        fy = intrinsic[1, 1]        # | 0   0   1  |
        return cx, cy, fx, fy


#### UTILS #####
def create_rays(f_x: float,
                f_y: float,
                c_x: float,
                c_y: float,
                p_x: torch.Tensor,
                p_y: torch.Tensor) -> torch.Tensor:
    """
    Create normalized ray directions in the camera frame for a grid of pixels
    :param f_x: <float> focal length in x
    :param f_y: <float> focal length in y
    :param c_x: <float> principal point in x
    :param c_y: <float> principal point in y
    :param p_x: <torch.Tensor: cols> pixel coordinates in x (columns)
    :param p_y: <torch.Tensor: rows> pixel coordinates in y (rows)
    :return: <torch.Tensor: rows, cols, 3> normalized ray directions
    """
    grid_y, grid_x = torch.meshgrid(p_y, p_x, indexing='ij')
    direction = torch.stack(((grid_x - c_x) / f_x, (grid_y - c_y) / f_y, torch.ones_like(grid_x)), dim=2)
    return direction / torch.linalg.norm(direction, dim=2, keepdim=True)


def sphere_trace(origin: torch.Tensor,
                 direction: torch.Tensor,
                 shape: TSDFShapeManifold,
                 pose_t: torch.Tensor,
                 pose_r: torch.Tensor,
                 max_steps: int = 100,
                 stop_epsilon: float = 1e-3,
                 max_dist: float = 80.0,
                 min_step: float = 0.01) -> (torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor):
    """
    Sphere tracing of many rays against the tsdf shape.
    Outside of the voxel grid the step length is the distance to the grid, inside it is the tsdf value
    (at least min_step).
    :param origin: <torch.Tensor: 3> common origin of all rays (reference frame)
    :param direction: <torch.Tensor: n, 3> normalized ray directions (reference frame)
    :param shape: <TSDFShapeManifold> shape object
    :param pose_t: <torch.Tensor: 3> object center in the reference frame
    :param pose_r: <torch.Tensor: 3, 3> object rotation (object -> reference frame)
    :param max_steps: <int> maximum number of steps
    :param stop_epsilon: <float> tsdf threshold for a hit
    :param max_dist: <float> maximum ray length
    :param min_step: <float> minimal step length inside the grid
    :return: <torch.Tensor: n (bool)> hit mask
             <torch.Tensor: n, 3> final points in object coordinates
             <torch.Tensor: n> final tsdf values
             <torch.Tensor: n, 3> spatial tsdf gradients at the final points
    """
    dev, dtype = direction.device, direction.dtype
    n = direction.shape[0]
    grid = shape.get_grid_torch(dtype=dtype, device=dev)
    ext, bs = shape.params.extend, shape.params.bin_size
    dims = torch.tensor(grid.shape, dtype=dtype, device=dev)
    lo = torch.tensor([ext[0], ext[2], ext[4]], dtype=dtype, device=dev)
    bs_t = torch.tensor(bs, dtype=dtype, device=dev)
    hi = lo + (dims - 1) * bs_t                     # last voxel corner -> region where interpolation is valid

    # rays in object coordinates: x_o(t) = o_o + t * d_o
    origin_o = (origin - pose_t) @ pose_r
    dir_o = direction @ pose_r

    # ray / box intersection (slab method): rays that miss the voxel grid can not hit the object,
    # the others start at the entry point of the grid and stop when they leave it
    safe_d = torch.where(dir_o.abs() < 1e-12, torch.full_like(dir_o, 1e-12), dir_o)
    t1, t2 = (lo - origin_o) / safe_d, (hi - origin_o) / safe_d
    t_near = torch.clamp(torch.max(torch.minimum(t1, t2), dim=1).values, min=0)
    t_far = torch.clamp(torch.min(torch.maximum(t1, t2), dim=1).values, max=max_dist)

    t = t_near.clone()
    hit = torch.zeros(n, dtype=torch.bool, device=dev)
    points_o = origin_o + t[:, None] * dir_o
    sdf, _, grad = tsdf_lookup(points_o, grid, ext, bs, return_grad=True)
    active = torch.nonzero(t_far >= t_near).squeeze(1)

    for _ in range(max_steps):
        if active.numel() == 0:
            break
        p = origin_o + t[active, None] * dir_o[active]
        vals, inside, g = tsdf_lookup(p, grid, ext, bs, return_grad=True)
        points_o[active], sdf[active], grad[active] = p, vals, g

        new_hit = inside & (vals < stop_epsilon)
        hit[active[new_hit]] = True

        # step length: tsdf value inside the grid, distance to the grid outside of it
        dist_box = torch.linalg.norm(torch.clamp(lo - p, min=0) + torch.clamp(p - hi, min=0), dim=1)
        step = torch.where(inside, torch.clamp(vals, min=min_step), dist_box + 1e-4)
        t[active] += step

        keep = ~new_hit & (t[active] <= t_far[active])
        active = active[keep]

    return hit, points_o, sdf, grad


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """
    Differentiable exponential map so(3) -> SO(3) (Rodrigues formula)
    :param omega: <torch.Tensor: 3> axis angle vector (rotation axis * angle in radians)
    :return: <torch.Tensor: 3, 3> rotation matrix
    """
    theta2 = torch.sum(omega * omega)
    theta = torch.sqrt(theta2 + 1e-24)
    small = theta2 < 1e-8
    a = torch.where(small, 1 - theta2 / 6, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta2 / 24, (1 - torch.cos(theta)) / (theta2 + 1e-24))
    zero = torch.zeros((), dtype=omega.dtype, device=omega.device)
    k = torch.stack((torch.stack((zero, -omega[2], omega[1])),
                     torch.stack((omega[2], zero, -omega[0])),
                     torch.stack((-omega[1], omega[0], zero))))
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device)
    return eye + a * k + b * (k @ k)


def silhouette_energy(pi: torch.Tensor,
                      p_fg: torch.Tensor,
                      p_bg: Optional[torch.Tensor] = None,
                      eps: float = 1e-6) -> torch.Tensor:
    """
    Silhouette alignment energy (Eq. 4.7 / 4.8):
        E = 1/|Omega| sum_p -ln( p_fg(p) * pi(p) + p_bg(p) * (1 - pi(p)) )
    :param pi: <torch.Tensor: rows, cols> rendered silhouette probabilities (render_silhouette)
    :param p_fg: <torch.Tensor: rows, cols> foreground probability of each pixel (e.g. segmentation mask)
    :param p_bg: <torch.Tensor: rows, cols> background probability (default: 1 - p_fg)
    :param eps: <float> numerical stabilisation of the logarithm
    :return: <torch.Tensor> scalar energy
    """
    p_fg = torch.as_tensor(p_fg, dtype=pi.dtype, device=pi.device)
    p_bg = 1 - p_fg if p_bg is None else torch.as_tensor(p_bg, dtype=pi.dtype, device=pi.device)
    return torch.mean(-torch.log(p_fg * pi + p_bg * (1 - pi) + eps))
