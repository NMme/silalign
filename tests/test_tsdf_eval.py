import numpy as np
import torch

from silalign import multi_point_tsdf_calc, multi_point_tsdf_calc_torch, tsdf_lookup
from silalign.tsdf_eval import OUTSIDE_OFFSET


def _random_points(manifold, n=4000, seed=0):
    e = manifold.params.extend
    rng = np.random.default_rng(seed)
    return rng.uniform([e[0] + 0.2, e[2] + 0.2, e[4] + 0.2], [e[1] - 0.2, e[3] - 0.2, e[5] - 0.2], (n, 3))


def test_numpy_and_torch_agree(manifold):
    pts = _random_points(manifold)
    p = manifold.params
    v_np, g_np = multi_point_tsdf_calc(pts, manifold.get_grid(), p.extend, p.bin_size, return_grad=True)
    v_t, g_t = multi_point_tsdf_calc_torch(torch.tensor(pts, dtype=torch.float32), manifold.get_grid_torch(),
                                           p.extend, p.bin_size, return_grad=True)
    assert np.allclose(v_np, v_t.numpy(), atol=1e-5)
    assert np.allclose(g_np, g_t.numpy(), atol=1e-4)


def test_interpolation_reproduces_grid_values(synthetic_manifold):
    m = synthetic_manifold
    p = m.params
    grid = m.get_grid()
    idx = np.array([[10, 20, 15], [30, 30, 20], [45, 12, 30]])
    pts = np.array([p.extend[0], p.extend[2], p.extend[4]]) + idx * np.array(p.bin_size)
    vals, _ = multi_point_tsdf_calc(pts, grid, p.extend, p.bin_size)
    assert np.allclose(vals, grid[idx[:, 0], idx[:, 1], idx[:, 2]])


def test_points_outside_grid_are_positive(synthetic_manifold):
    p = synthetic_manifold.params
    pts = np.array([[p.extend[1] + 1.0, 0, 0], [0, p.extend[2] - 0.5, 0], [0, 0, 50.0]])
    vals, grad = multi_point_tsdf_calc(pts, synthetic_manifold.get_grid(), p.extend, p.bin_size, return_grad=True)
    assert np.allclose(vals, np.linalg.norm(pts, axis=1) + OUTSIDE_OFFSET)
    assert np.allclose(np.linalg.norm(grad, axis=1), 1.0)


def _finite_difference_grad(manifold, pts, bin_size, eps=1e-5):
    p = manifold.params
    fd = np.zeros_like(pts)
    for k in range(3):
        e = np.zeros(3)
        e[k] = eps
        fd[:, k] = (multi_point_tsdf_calc(pts + e, manifold.get_grid(), p.extend, bin_size)[0] -
                    multi_point_tsdf_calc(pts - e, manifold.get_grid(), p.extend, bin_size)[0]) / (2 * eps)
    return fd


def test_analytic_gradient_matches_finite_differences(manifold):
    pts = _random_points(manifold, n=2000, seed=1)
    p = manifold.params
    _, grad = multi_point_tsdf_calc(pts, manifold.get_grid(), p.extend, p.bin_size, return_grad=True)
    fd = _finite_difference_grad(manifold, pts, p.bin_size)
    # the interpolated field is only piecewise smooth, ignore the few points directly on a voxel boundary
    err = np.abs(grad - fd).max(axis=1)
    assert np.quantile(err, 0.99) < 1e-4


def test_gradient_with_anisotropic_voxels(synthetic_manifold):
    m = synthetic_manifold
    bin_size = (0.1, 0.2, 0.05)
    pts = _random_points(m, n=2000, seed=2) * np.array([1.0, 1.0, 0.4])
    _, grad = multi_point_tsdf_calc(pts, m.get_grid(), m.params.extend, bin_size, return_grad=True)
    fd = _finite_difference_grad(m, pts, bin_size)
    err = np.abs(grad - fd).max(axis=1)
    assert np.quantile(err, 0.99) < 1e-4


def test_autograd_matches_analytic_gradient(manifold):
    p = manifold.params
    pts = torch.tensor(_random_points(manifold, n=500, seed=3), dtype=torch.float64, requires_grad=True)
    grid = manifold.get_grid_torch(dtype=torch.float64)
    vals, _, grad = tsdf_lookup(pts, grid, p.extend, p.bin_size, return_grad=True)
    vals.sum().backward()
    assert torch.allclose(pts.grad, grad.detach(), atol=1e-10)


def test_autograd_wrt_shape_weights(synthetic_manifold):
    m = synthetic_manifold
    p = m.params
    pts = torch.tensor(_random_points(m, n=200, seed=4), dtype=torch.float64)
    w = torch.zeros(p.r, dtype=torch.float64, requires_grad=True)
    vals, _, _ = tsdf_lookup(pts, m.get_grid_torch(weights=w, dtype=torch.float64), p.extend, p.bin_size)
    vals.sum().backward()
    # finite differences w.r.t. the first weight
    eps = 1e-6
    w_p, w_m = torch.zeros(p.r, dtype=torch.float64), torch.zeros(p.r, dtype=torch.float64)
    w_p[0], w_m[0] = eps, -eps
    f = lambda ww: tsdf_lookup(pts, m.get_grid_torch(weights=ww, dtype=torch.float64), p.extend, p.bin_size)[0].sum()
    fd = (f(w_p) - f(w_m)) / (2 * eps)
    assert torch.isclose(w.grad[0], fd, rtol=1e-5)
