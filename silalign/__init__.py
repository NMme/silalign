"""
silalign: differentiable silhouette rendering of TSDF shape priors.
"""
from .data_classes import Box, Camera, Mesh, Image, SegmentationImage, BinaryMask, view_points
from .tsdf_eval import tsdf_lookup, multi_point_tsdf_calc, multi_point_tsdf_calc_torch
from .tsdf_manifold_handler import (TSDFShapeManifold, TSDFShapeManifoldParams, TSDFShapeManifoldLoader,
                                    read_matrix_from_binary, create_synthetic_manifold)
from .sdf_rendering import SDFSilhouetteRenderer, create_rays, sphere_trace, so3_exp, silhouette_energy

try:  # visualisation needs the optional dependencies plotly and matplotlib
    from .visualizer import PlotlyPlot
except ImportError:  # pragma: no cover
    PlotlyPlot = None

__version__ = "0.1.0"
