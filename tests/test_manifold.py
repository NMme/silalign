import numpy as np
import pytest

from silalign import TSDFShapeManifoldLoader


def test_mesh_is_centered(manifold):
    v = manifold.mesh.vertices
    assert np.allclose((v.max(0) + v.min(0)) / 2, 0, atol=1e-9)
    w, l, h = manifold.get_bbox_dim()
    assert l > w > 0 and h > 0


def test_mesh_surface_is_zero_level_set(manifold):
    from silalign import multi_point_tsdf_calc
    p = manifold.params
    vals, _ = multi_point_tsdf_calc(manifold.mesh.vertices, manifold.get_grid(), p.extend, p.bin_size)
    assert np.abs(vals).max() < 1e-6


def test_update_scale_is_absolute(synthetic_manifold):
    m = synthetic_manifold
    dims = np.array(m.get_bbox_dim())
    m.update_scale(2.0)
    m.update_scale(2.0)       # calling twice must not compound
    assert np.allclose(np.array(m.get_bbox_dim()), 2 * dims, rtol=1e-6)
    m.update_scale(1.0)
    assert np.allclose(np.array(m.get_bbox_dim()), dims, rtol=1e-6)


def test_weights_change_shape(synthetic_manifold):
    m = synthetic_manifold
    dims = np.array(m.get_bbox_dim())
    m.update_weights(np.array([1.0, -1.0, 0.5, 0.0, 0.3]))
    assert not np.allclose(np.array(m.get_bbox_dim()), dims)
    m.update_weights(np.zeros(m.params.r))
    assert np.allclose(np.array(m.get_bbox_dim()), dims)


def test_missing_data_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        TSDFShapeManifoldLoader(str(tmp_path))
