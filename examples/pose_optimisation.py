#!/usr/bin/env python
"""
Example: render a TSDF shape prior into a camera image and recover the object pose from a target silhouette by
gradient descent on the (differentiable) silhouette alignment energy.

    python examples/pose_optimisation.py                 # synthetic shape, runs out of the box
    python examples/pose_optimisation.py --data ./data   # shape manifold of Engelmann et al. (see README)

Results are written to ./output.
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image
from pyquaternion import Quaternion

from silalign import (SDFSilhouetteRenderer, TSDFShapeManifoldLoader, create_synthetic_manifold,
                             silhouette_energy, so3_exp)

# nuScenes CAM_FRONT calibration (camera -> ego frame)
CAM_TRANSLATION = np.array([1.70079118954, 0.0159456324149, 1.51095763913])
CAM_ROTATION = Quaternion([0.4998015430569128, -0.5030316162024876, 0.4997798114386805, -0.49737083824542755])
CAM_INTRINSIC = np.array([[1266.417203046554, 0.0, 816.2670197447984],
                          [0.0, 1266.417203046554, 491.50706579294757],
                          [0.0, 0.0, 1.0]])


def overlay(target: np.ndarray, estimate: np.ndarray) -> Image.Image:
    """ red: target only, green: estimate only, yellow: overlap """
    img = np.zeros(target.shape + (3,), dtype=np.uint8)
    img[..., 0] = target * 255
    img[..., 1] = estimate * 255
    return Image.fromarray(img)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=None, help='folder with the shape manifold binaries (optional)')
    parser.add_argument('--out', default='output', help='output folder')
    parser.add_argument('--iterations', type=int, default=300)
    parser.add_argument('--down-sample', type=int, default=4, help='use every n-th pixel for the optimisation')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    manifold = TSDFShapeManifoldLoader(args.data).get_manifold() if args.data else create_synthetic_manifold()
    renderer = SDFSilhouetteRenderer(CAM_INTRINSIC, CAM_TRANSLATION, CAM_ROTATION, img_width=1600, img_height=900)
    print('rendering on', renderer.device)

    # ground truth pose (object -> ego frame): 10m in front of the car, rotated by 35 degrees
    gt_center = np.array([10.0, 1.0, 0.8])
    gt_rot = Quaternion(axis=[0, 0, 1], degrees=35).rotation_matrix

    # 1) full resolution binary silhouette by sphere tracing
    t0 = time.time()
    mask, _, _, _ = renderer.render_sdf(manifold, gt_center, gt_rot)
    print('sphere tracing (1600x900): %.2fs' % (time.time() - t0))
    Image.fromarray(mask).save(os.path.join(args.out, 'silhouette_sphere_tracing.png'))

    # 2) differentiable silhouette (projection function pi) at reduced resolution
    renderer.create_ray_sample_points(down_sample=args.down_sample, step_length=0.05, max_dist=30)
    t0 = time.time()
    with torch.no_grad():
        pi_gt = renderer.render_silhouette(manifold, gt_center, gt_rot, xi=20.0)
    print('projection function (%ix%i): %.3fs' % (pi_gt.shape[1], pi_gt.shape[0], time.time() - t0))
    Image.fromarray((pi_gt.cpu().numpy() * 255).astype(np.uint8)).save(os.path.join(args.out, 'projection_pi.png'))

    # target "segmentation": foreground probability from the ground truth silhouette
    p_fg = (pi_gt > 0.5).float() * 0.98 + 0.01

    # 3) pose optimisation from a perturbed initial pose (translation + axis angle rotation update)
    t = torch.tensor(gt_center + [0.3, 0.5, 0.2], dtype=torch.float32, device=renderer.device, requires_grad=True)
    omega = torch.tensor([0.0, 0.0, 0.25], dtype=torch.float32, device=renderer.device, requires_grad=True)
    rot_init = torch.tensor(gt_rot, dtype=torch.float32, device=renderer.device)
    opt = torch.optim.Adam([t, omega], lr=0.02)

    def report(it, energy):
        err = t.detach().cpu().numpy() - gt_center
        r_err = so3_exp(omega.detach().cpu())
        angle = np.degrees(np.arccos(np.clip((torch.trace(r_err).item() - 1) / 2, -1, 1)))
        print('iter %3i  energy %.4f  depth error %.3fm  lateral error %.3fm  rotation error %.2fdeg' %
              (it, energy, abs(err[0]), np.linalg.norm(err[1:]), angle))

    with torch.no_grad():
        pi_init = renderer.render_silhouette(manifold, t, so3_exp(omega) @ rot_init)
    for it in range(args.iterations):
        # coarse to fine: start with smooth silhouettes (wide basin of convergence), end with sharp ones
        xi = 2.0 * 10 ** min(1.0, it / (0.66 * args.iterations))
        opt.zero_grad()
        pi = renderer.render_silhouette(manifold, t, so3_exp(omega) @ rot_init, xi=xi)
        energy = silhouette_energy(pi, p_fg)
        energy.backward()
        opt.step()
        if it % 50 == 0 or it == args.iterations - 1:
            report(it, energy.item())
    # note: a silhouette constrains the depth (distance along the viewing ray) only weakly, so the depth error
    # stays larger than the lateral error - in practice it is fixed by other cues (lidar, stereo, ground plane)

    with torch.no_grad():
        pi_final = renderer.render_silhouette(manifold, t, so3_exp(omega) @ rot_init)
    target = (pi_gt > 0.5).cpu().numpy()
    overlay(target, (pi_init > 0.5).cpu().numpy()).save(os.path.join(args.out, 'overlay_initial.png'))
    overlay(target, (pi_final > 0.5).cpu().numpy()).save(os.path.join(args.out, 'overlay_optimised.png'))
    print('results written to', os.path.abspath(args.out))


if __name__ == '__main__':
    main()
