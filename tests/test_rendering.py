import numpy as np
import pytest
import torch

from silalign import silhouette_energy, so3_exp
from conftest import object_pose, project_mesh, iou


@pytest.mark.parametrize('yaw', [0.0, 0.6, -2.0])
def test_sample_point_silhouette_matches_mesh(manifold, renderer, yaw):
    center, rot = object_pose(yaw)
    renderer.create_ray_sample_points(down_sample=2, step_length=0.05, max_dist=30)
    pi = renderer.render_silhouette(manifold, center, rot).detach().cpu().numpy()
    ref = project_mesh(manifold.mesh, center, rot, down_sample=2)
    assert iou(pi > 0.5, ref) > 0.95


@pytest.mark.parametrize('yaw', [0.0, 0.6, -2.0])
def test_sphere_tracing_matches_mesh(manifold, renderer, yaw):
    center, rot = object_pose(yaw)
    mask, pts, sdf, grad = renderer.render_sdf(manifold, center, rot)
    assert mask.shape == renderer.img_shape and pts.shape == renderer.img_shape + (3,)
    ref = project_mesh(manifold.mesh, center, rot)
    assert iou(mask, ref) > 0.95
    # hit points lie on the surface
    assert np.all(sdf[mask] < 1e-3) and np.all(sdf[mask] > -0.1)


def test_sphere_tracing_and_sample_points_use_same_pose_convention(synthetic_manifold, renderer):
    center, rot = object_pose(0.9, center=(9.0, 2.5, 0.8))
    mask, _, _, _ = renderer.render_sdf(synthetic_manifold, center, rot, down_sample=2)
    renderer.create_ray_sample_points(down_sample=2, step_length=0.05, max_dist=30)
    pi = renderer.render_silhouette(synthetic_manifold, center, rot).detach().cpu().numpy()
    assert iou(mask, pi > 0.5) > 0.95


def test_lazy_render(synthetic_manifold, renderer):
    center, rot = object_pose(0.6)
    full = renderer.render_sdf(synthetic_manifold, center, rot)[0]
    lazy = renderer.lazy_render_sdf(synthetic_manifold, center, rot, interpolate=True)
    assert lazy[0].shape == renderer.img_shape
    assert iou(full, lazy[0]) > 0.9
    small = renderer.lazy_render_sdf(synthetic_manifold, center, rot, interpolate=False)
    assert small[0].shape == (113, 200)


def test_render_sdf_from_sample_points_shapes(synthetic_manifold, renderer):
    renderer.create_ray_sample_points(down_sample=8, step_length=0.5, max_dist=20)
    center, rot = object_pose()
    pts, sdfs, grads = renderer.render_sdf_from_sample_points(synthetic_manifold, center, rot)
    n_rays = renderer.ray_grid_shape[0] * renderer.ray_grid_shape[1]
    assert pts.shape[0] == n_rays and sdfs.shape == pts.shape[:2] and grads.shape == pts.shape
    assert renderer.ray_sample_mask.sum() == n_rays


def test_so3_exp():
    omega = torch.tensor([0.3, -0.2, 0.5], dtype=torch.float64)
    R = so3_exp(omega)
    assert torch.allclose(R @ R.T, torch.eye(3, dtype=torch.float64), atol=1e-12)
    assert torch.isclose(torch.det(R), torch.tensor(1.0, dtype=torch.float64))
    assert torch.allclose(so3_exp(torch.zeros(3, dtype=torch.float64)), torch.eye(3, dtype=torch.float64))
    # gradient at zero is finite
    w = torch.zeros(3, requires_grad=True)
    so3_exp(w).sum().backward()
    assert torch.all(torch.isfinite(w.grad))


def test_energy_gradient_matches_finite_differences(synthetic_manifold, renderer):
    """ autograd gradient of the silhouette energy w.r.t. translation and rotation (float64, local check:
    the energy is only piecewise smooth on the voxel scale, so the finite difference step has to be small) """
    renderer.dtype = torch.float64
    renderer.create_ray_sample_points(down_sample=4, step_length=0.05, max_dist=30)
    center, rot = object_pose(0.6)
    target = (renderer.render_silhouette(synthetic_manifold, center, rot, xi=50.0) > 0.5).double() * 0.98 + 0.01
    rot_t = torch.tensor(rot, dtype=torch.float64)

    def energy(t, w):
        return silhouette_energy(renderer.render_silhouette(synthetic_manifold, t, so3_exp(w) @ rot_t, xi=5.0),
                                 target)

    t = torch.tensor(center + [0.3, -0.2, 0.0], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([0.0, 0.0, 0.1], dtype=torch.float64, requires_grad=True)
    energy(t, w).backward()
    assert torch.linalg.norm(t.grad) > 1e-3 and torch.linalg.norm(w.grad) > 1e-3
    eps = 1e-5
    for k in range(3):
        d = torch.zeros(3, dtype=torch.float64)
        d[k] = eps
        with torch.no_grad():
            fd_t = (energy(t + d, w) - energy(t - d, w)) / (2 * eps)
            fd_w = (energy(t, w + d) - energy(t, w - d)) / (2 * eps)
        assert torch.isclose(t.grad[k], fd_t, rtol=0.05, atol=2e-4)
        assert torch.isclose(w.grad[k], fd_w, rtol=0.05, atol=2e-4)


def test_pose_optimisation_converges(synthetic_manifold, renderer):
    """ gradient descent on the silhouette energy recovers a translation offset """
    renderer.create_ray_sample_points(down_sample=4, step_length=0.05, max_dist=30)
    center, rot = object_pose(0.6)
    target = (renderer.render_silhouette(synthetic_manifold, center, rot, xi=50.0) > 0.5).float()
    t = torch.tensor(center + [0.0, 0.4, 0.15], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([t], lr=0.03)
    for _ in range(80):
        opt.zero_grad()
        e = silhouette_energy(renderer.render_silhouette(synthetic_manifold, t, rot, xi=10.0), target * 0.98 + 0.01)
        e.backward()
        opt.step()
    # depth is ambiguous for silhouettes, the lateral offset (ego y / z) has to be recovered
    err = (t.detach().numpy() - center)[1:]
    assert np.linalg.norm(err) < 0.1


def test_silhouette_energy_values():
    pi = torch.tensor([[1.0, 0.0]])
    assert silhouette_energy(pi, torch.tensor([[1.0, 0.0]])) < 1e-5
    assert silhouette_energy(pi, torch.tensor([[0.0, 1.0]])) > 10


def test_two_stage_min_equals_brute_force(manifold, renderer):
    """ render_silhouette (arg-min search + single sample evaluation) == minimum over all ray samples """
    from silalign import tsdf_lookup
    renderer.dtype = torch.float64
    renderer.create_ray_sample_points(down_sample=8, step_length=0.05, max_dist=30)
    center, rot = object_pose(0.6)
    xi = 5.0

    t = torch.tensor(center, dtype=torch.float64, requires_grad=True)
    pi = renderer.render_silhouette(manifold, t, rot, xi=xi)
    pi.sum().backward()

    t_bf = torch.tensor(center, dtype=torch.float64, requires_grad=True)
    samples = renderer.ray_samples
    pts = (samples.reshape(-1, 3) - t_bf) @ torch.tensor(rot, dtype=torch.float64)
    vals, _, _ = tsdf_lookup(pts, manifold.get_grid_torch(dtype=torch.float64), manifold.params.extend,
                             manifold.params.bin_size)
    pi_bf = torch.sigmoid(-xi * vals.reshape(samples.shape[:2]).min(dim=1).values).reshape(renderer.ray_grid_shape)
    pi_bf.sum().backward()

    assert torch.allclose(pi.detach(), pi_bf.detach(), atol=1e-10)
    assert torch.allclose(t.grad, t_bf.grad, rtol=1e-8, atol=1e-10)
