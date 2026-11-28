# silalign

[![tests](https://github.com/NMme/silalign/actions/workflows/tests.yml/badge.svg)](https://github.com/NMme/silalign/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Differentiable silhouette alignment of TSDF shape priors – a small, tested reference implementation in PyTorch.**

`silalign` renders the silhouette of an object represented by a truncated signed distance function (TSDF) on a
voxel grid – for example a car from the shape manifold of Engelmann et al. [1] – into a pinhole camera image.
The rendering is differentiable w.r.t. the **object pose** and the **shape weights**, so pose and shape can be
fitted to a 2D instance segmentation mask by gradient descent (analysis-by-synthesis).

<p align="center"><i>red: target silhouette · green: estimate · yellow: overlap</i></p>

| initial pose (0.6 m, 14° off) | after optimisation |
|---|---|
| ![initial](docs/overlay_initial.png) | ![optimised](docs/overlay_optimised.png) |

## Scope and relation to prior work

This repository **does not claim a new method**. It is a compact, readable and tested implementation of a
well-known technique, written during my master's thesis:

* The **shape prior** (PCA manifold of TSDF voxel grids) and the idea of aligning it to image evidence are from
  Engelmann et al. [1].
* The **silhouette energy** and a differentiable **projection function** over samples along each camera ray are
  from Wang et al. (DirectShape) [2], who take a product of sigmoids over all samples.
* The projection function used here keeps only the sample with the **minimal signed distance** per ray,
  `π = sigmoid(-ξ · min_t Φ(c + t·v))`. This is the same formulation as the mask term of IDR (Yariv et al.) [3],
  including the trick of evaluating the gradient only at the fixed arg-min sample.

What this repository adds is the engineering around it: a single-file differentiable TSDF evaluation, a
consistent pose convention, a sphere tracer, a synthetic shape manifold so that everything runs without
external data, and tests that check every gradient against finite differences.

If you are looking for a general purpose differentiable renderer, have a look at
[PyTorch3D](https://github.com/facebookresearch/pytorch3d), [Kaolin](https://github.com/NVIDIAGameWorks/kaolin)
or [nvdiffrast](https://github.com/NVlabs/nvdiffrast). `silalign` is useful when you want something small that
you can read in an afternoon, specifically for fitting voxel SDF shape priors to masks.

## Method

For every pixel `p` a ray is cast from the camera center and sampled at regular distances. The samples are
transformed into the object frame and the TSDF `Φ` is evaluated by trilinear interpolation:

```
π(Φ, p) = sigmoid( -ξ · min_{x_i ∈ ray(p)} Φ(x_i) )            projection function
E       = 1/|Ω| Σ_p -ln( p_fg(p) · π(Φ, p) + p_bg(p) · (1 - π(Φ, p)) )   silhouette energy
```

Pixels whose ray passes through the object (`Φ < 0`) get values close to 1, all others close to 0; `ξ` controls
the sharpness of the contour. `p_fg` / `p_bg` are the foreground / background probabilities from a segmentation.

The minimum is computed in two steps: the arg-min sample of every ray is found without gradients (only samples
inside the voxel grid are evaluated, using a ray/box intersection), then only this sample is evaluated with
autograd. Value and gradient are identical to the minimum over all samples (verified in the tests), at a fraction
of the memory.

Gradients w.r.t. translation, rotation (e.g. axis-angle via `so3_exp`) and the shape weights come from PyTorch
autograd. A fast, non-differentiable **sphere tracer** renders binary full-resolution silhouettes and returns the
surface points and analytic TSDF gradients.

## Installation

```bash
git clone https://github.com/NMme/silalign.git && cd silalign
pip install -e .            # core: numpy, torch, pyquaternion, scikit-image, pillow
pip install -e ".[dev]"     # + plotly / matplotlib for visualisation and pytest
```

A CUDA GPU is used automatically if available.

## Shape manifold data

The car shape manifold of Engelmann et al. [1] is **not** included. Obtain it from the authors and place the files
in `./data`:

```
data/
├── meta_data.json      # {"mean-shape": "mean_shape.bin", "V": "V.bin", "S": "S.bin", "Params": {...}}
├── mean_shape.bin
├── V.bin
└── S.bin
```

Without the data, tests and examples use a synthetic manifold (`create_synthetic_manifold()`): a rounded box with
a few smooth deformation modes.

## Quick start

```python
import torch
from silalign import (SDFSilhouetteRenderer, TSDFShapeManifoldLoader, create_synthetic_manifold,
                      silhouette_energy, so3_exp)

manifold = create_synthetic_manifold()            # or: TSDFShapeManifoldLoader('./data').get_manifold()
renderer = SDFSilhouetteRenderer(cam_intrinsic, cam_translation, cam_orientation, img_width=1600, img_height=900)

# binary silhouette (1600x900) by sphere tracing
mask, points, sdf, grad = renderer.render_sdf(manifold, center, rotation_matrix)

# differentiable silhouette on every 4th pixel
renderer.create_ray_sample_points(down_sample=4, step_length=0.05, max_dist=30)
t = torch.tensor(center_init, dtype=torch.float32, requires_grad=True)
omega = torch.zeros(3, requires_grad=True)                       # rotation update (axis angle)
pi = renderer.render_silhouette(manifold, t, so3_exp(omega) @ torch.tensor(rot_init, dtype=torch.float32))
energy = silhouette_energy(pi, renderer.downsample_to_ray_grid(segmentation_probability))
energy.backward()                                                 # -> t.grad, omega.grad
```

## Example: pose optimisation

```bash
python examples/pose_optimisation.py                 # synthetic shape
python examples/pose_optimisation.py --data ./data   # Engelmann et al. shape manifold
```

The example renders a target silhouette, perturbs the pose and recovers it with Adam and a coarse-to-fine
schedule for `ξ` (300 iterations, 400×225 rays). Results:

| shape | lateral error | depth error | rotation error |
|---|---|---|---|
| synthetic | 2.3 cm | 19 cm | 2.6° |
| Engelmann et al. car | 2.2 cm | 23 cm | 1.9° |

Runtime on a CPU: ~2 s for a 1600×900 sphere traced silhouette, ~1 s per differentiable rendering at
400×225 (forward + backward is faster on a GPU).

## Limitations

* **Silhouettes only.** There is no photometric term, so the distance along the viewing direction is only weakly
  constrained – the depth error above is expected, not a bug. Multiple views, lidar or a ground plane resolve it.
* **One object, no occlusion handling**, no batching over objects or images.
* **Voxel TSDF shapes only** (no mesh or neural SDF input).
* Not optimised for real-time use.

## Conventions

| quantity | convention |
|---|---|
| camera pose `cam_translation`, `cam_orientation` | camera → reference frame, `x_ref = R_cam x_cam + t_cam` (as in nuScenes `calibrated_sensor`) |
| camera frame | x right, y down, z forward |
| object pose `center`, `rotation` | object → reference frame, `x_ref = R_obj x_obj + c` (as `Box.rotation_matrix`) |
| object frame | origin at the center of the shape's bounding box, x = length, y = width, z = height |
| images | `numpy` arrays / tensors of shape `(height, width)` |

## Package overview

| module | content |
|---|---|
| `sdf_rendering` | `SDFSilhouetteRenderer`, `sphere_trace`, `silhouette_energy`, `so3_exp` |
| `tsdf_eval` | differentiable trilinear TSDF evaluation (`tsdf_lookup`) with analytic spatial gradients |
| `tsdf_manifold_handler` | loading / handling the shape manifold, marching cubes mesh, synthetic manifold |
| `data_classes` | `Box`, `Camera`, `Mesh`, `Image`, `BinaryMask` |
| `utils` | rotation parametrisations and pose Jacobians, 2D box matching, hypothesis distances |
| `visualizer` | Plotly 3D plots of shapes, boxes, point clouds and gradients (optional dependency) |

## Tests

```bash
pytest
```

The test suite checks that

* rendered silhouettes (differentiable and sphere traced) match a rasterisation of the marching cubes mesh
  (IoU > 0.95) for several poses,
* analytic TSDF gradients, autograd gradients and gradients of the energy w.r.t. pose and shape weights agree
  with finite differences,
* the two-step minimum is identical to the brute-force minimum over all samples,
* a pose optimisation converges.

Tests that need the Engelmann et al. data are skipped if `./data` is missing.

## Citing

If this code is useful for your work, please cite the original methods [1–3]. A `CITATION.cff` for this
repository is included.

## References

1. F. Engelmann, J. Stückler, B. Leibe. *Joint Object Pose Estimation and Shape Reconstruction in Urban Street
   Scenes Using 3D Shape Priors.* GCPR 2016.
2. R. Wang, N. Yang, J. Stückler, D. Cremers. *DirectShape: Direct Photometric Alignment of Shape Priors for Visual
   Vehicle Pose and Shape Estimation.* ICRA 2020.
3. L. Yariv, Y. Kasten, D. Moran, M. Galun, M. Atzmon, R. Basri, Y. Lipman. *Multiview Neural Surface
   Reconstruction by Disentangling Geometry and Appearance.* NeurIPS 2020. arXiv:2003.09852.

## License

MIT, see [LICENSE](LICENSE). `view_points` and `simpleBox` in `silalign/data_classes.py` are adapted from the
[nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit) (Apache License 2.0).
