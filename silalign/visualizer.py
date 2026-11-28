#!/usr/bin/env python
"""
visualizer.py: Visualization classes and functions.
Main class provides methods to populate a Plotly 3D figure with various data plots.
"""

import os
import typing

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
from pyquaternion import Quaternion

from .data_classes import Box

__author__ = "Niels Maier"


class PlotlyPlot:
    """
    Class to create Plotly plots
    """

    def __init__(self, file_root: str = None):
        """
        :param file_root: <str> path to directory to save plots in
        """
        self.file_root = file_root if file_root is not None else '.'
        self.figure = go.Figure()

    def add_shape(self,
                  mesh: typing.Any,
                  color: str = 'lightskyblue',
                  opacity: float = 0.5,
                  translation: tuple = None,
                  rotation: Quaternion = None,
                  plot_edges: bool = True) -> None:
        """
        Add mesh to plot
        :param mesh: <Mesh> mesh object, defined by vertices and faces
        :param color: <str> color of the mesh
        :param opacity: <float> opacity of the rendered object
        :param translation: <tuple: 3> additional translation of mesh object, given as (tx, ty, tz)
        :param rotation: <Quaternion> additional rotation to apply to shape (applied before the translation)
        :param plot_edges: <bool> flag if mesh edges shoudld be plotted
        """

        # get vertices and faces
        verts = mesh.vertices
        faces = mesh.faces

        # apply additionally specified rotation and translation
        if rotation is not None:
            verts = verts @ rotation.rotation_matrix.T
        if translation is not None:
            verts = verts + translation

        # unpack and scale+shift to center
        x, y, z = verts.T
        i, j, k = faces.T

        # add Mesh to figure
        plts = [go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color=color, opacity=opacity)]

        # plot triangle edges
        if plot_edges:
            tri_vertices = verts[faces]
            Xs = []
            Ys = []
            Zs = []
            for T in tri_vertices:
                Xs += [T[k % 3][0] for k in range(4)] + [None]
                Ys += [T[k % 3][1] for k in range(4)] + [None]
                Zs += [T[k % 3][2] for k in range(4)] + [None]

            # define the lines to be plotted
            plts += [go.Scatter3d(x=Xs, y=Ys, z=Zs, mode='lines', name='', line=dict(color='rgb(0, 0, 0)', width=1))]

        # add plot objects to figure
        self.figure.add_traces(plts)

    def add_pointcloud(self,
                       pointcloud: np.ndarray,
                       color: typing.Any = 1,
                       opacity: float = 0.8,
                       size: int = 2,
                       cmid: float = 0.0,
                       showscale: bool = True) -> None:
        """
        plot a point cloud
        :param pointcloud: <np.ndarray: 3, n> points of the point cloud organized as (x, y, z)
        :param color: <int>, <str> or <np.ndarray: n> color for all points or for each point individually
        :param opacity: <float> opacity of the pointcloud
        :param size: <int> point size
        :param cmid: <float> mid value of the colorscale
        :param showscale: <bool> flag to add colorscale to plot
        """
        # unpack pc coordinates
        xs, ys, zs = pointcloud[:3]

        # Add scatter plot
        trace = go.Scatter3d(x=xs, y=ys, z=zs, mode='markers', marker=dict(
                            size=size,
                            color=color,  # set color to an array/list of desired values
                            colorscale=px.colors.sequential.Agsunset,
                            cmid=cmid,
                            showscale=showscale,
                            opacity=opacity))
        self.figure.add_traces([trace])

    def add_bbox(self,
                 bbox: Box,
                 color: str = 'blue',
                 line_width: int = 1) -> None:
        """
        Plot a Bounding Box object
        :param bbox: <Box> NuScenes bounding box object
        :param color: <str> color of the bounding box
        :param line_width: <int> line width
        """
        # corner indices as returned by Box.corners(): 0-3 front face, 4-7 back face (same order),
        # corner i of the front face is connected to corner i + 4 of the back face
        pairs = [(0, 1), (1, 2), (2, 3), (3, 0),
                 (4, 5), (5, 6), (6, 7), (7, 4),
                 (0, 4), (1, 5), (2, 6), (3, 7)]

        # box corners
        corners = bbox.corners()

        # create coordinate list
        x_lines = []
        y_lines = []
        z_lines = []
        for p in pairs:
            for i in range(2):
                x_lines.append(corners[0][p[i]])
                y_lines.append(corners[1][p[i]])
                z_lines.append(corners[2][p[i]])
            x_lines.append(None)
            y_lines.append(None)
            z_lines.append(None)

        # create plot and add to figure
        trace = go.Scatter3d(x=x_lines, y=y_lines, z=z_lines, mode='lines', line=dict(color=color, width=line_width),
                             showlegend=False)
        self.figure.add_traces([trace])

    def add_coord_system(self,
                         translation: np.array,
                         orientation: Quaternion,
                         scale: float = 1.0,
                         arrow_tips: bool = True):
        """
        Draw a coordinate axis indicator with specified translation and orientation from global coordinate system
        :param translation: <np.ndarray: 3> translation vector
        :param orientation: <Quaternion> quaternion describing orientation Global -> Local
        :param scale: <float> scale of the coordinate axis (from unit length)
        :param arrow_tips: <bool> flag if arrow tips of axis should be plotted
        :return:
        """
        # get new center coordinates
        cx, cy, cz = translation

        # define base vector in global coordinates
        e_x = np.array([1, 0, 0])
        e_y = np.array([0, 1, 0])
        e_z = np.array([0, 0, 1])

        # transform the base vectors to the new orientation
        new_x = np.dot(orientation.rotation_matrix, e_x)
        new_y = np.dot(orientation.rotation_matrix, e_y)
        new_z = np.dot(orientation.rotation_matrix, e_z)

        # create axis end points
        end_x = translation + new_x * scale
        end_y = translation + new_y * scale
        end_z = translation + new_z * scale

        # create axis as list with start and endpoint
        x_axis = [[cx, end_x[0]], [cy, end_x[1]], [cz, end_x[2]]]
        y_axis = [[cx, end_y[0]], [cy, end_y[1]], [cz, end_y[2]]]
        z_axis = [[cx, end_z[0]], [cy, end_z[1]], [cz, end_z[2]]]

        # add each axis to the plot
        plt = []
        plt.append(go.Scatter3d(x=x_axis[0], y=x_axis[1], z=x_axis[2], mode='lines', line=dict(color='red', width=3),
                                showlegend=False))
        plt.append(go.Scatter3d(x=y_axis[0], y=y_axis[1], z=y_axis[2], mode='lines', line=dict(color='blue', width=3),
                                showlegend=False))
        plt.append(go.Scatter3d(x=z_axis[0], y=z_axis[1], z=z_axis[2], mode='lines', line=dict(color='green', width=3),
                                showlegend=False))

        # add cones
        if arrow_tips:
            plt.append(go.Cone(x=[x_axis[0][1]], y=[x_axis[1][1]], z=[x_axis[2][1]], u=[new_x[0]], v=[new_x[1]],
                               w=[new_x[2]], sizemode='absolute', sizeref=0.2, anchor='tip',
                               colorscale=['rgb(255, 0, 0)', 'rgb(253, 0, 0)'], showscale=False, showlegend=False))
            plt.append(go.Cone(x=[y_axis[0][1]], y=[y_axis[1][1]], z=[y_axis[2][1]], u=[new_y[0]], v=[new_y[1]],
                               w=[new_y[2]], sizemode='absolute', sizeref=0.2, anchor='tip',
                               colorscale=['rgb(0, 0, 255)', 'rgb(0, 0, 253)'], showscale=False, showlegend=False))
            plt.append(go.Cone(x=[z_axis[0][1]], y=[z_axis[1][1]], z=[z_axis[2][1]], u=[new_z[0]], v=[new_z[1]],
                               w=[new_z[2]], sizemode='absolute', sizeref=0.2, anchor='tip',
                               colorscale=['rgb(0, 255, 0)', 'rgb(0, 253, 0)'], showscale=False, showlegend=False))

        # add new plots to figure
        self.figure.add_traces(plt)

    def add_ground_plane(self,
                         plane_params: tuple,
                         extend_x: tuple = (-4, 4),
                         extend_y: tuple = (-4, 4),
                         opacity: float = 0.6,
                         plot_normal: bool = False) -> None:
        """
        Plot a ground plane from the plane parameterization for a given patch
        :param plane_params: <tuple: 4> ground plane parameters (a, b, c, d) such that: a*x + b*y + c*z = d
        :param extend_x: <tuple: 2> extend in x to plot plane for (x_min, x_max)
        :param extend_y: <tuple: 2> extend in y to plot plane for (y_min, y_max)
        :param opacity: <float> opacity of the surface plot
        :param plot_normal: <bool> flag if a normal vector should be plotted
        """
        # unpack plane params:
        a, b, c, d = plane_params
        # create mesh in extend
        x = np.linspace(extend_x[0], extend_x[1])
        y = np.linspace(extend_y[0], extend_y[1])
        X, Y = np.meshgrid(x, y)
        Z = 1/c * (d - a * X - b * Y)

        # create plots
        plt = []
        plt.append(go.Surface(x=X, y=Y, z=Z, opacity=opacity))

        # plot plane normal vector?
        if plot_normal:
            plane_normal = np.array([a, b, c])
            plane_normal = plane_normal / np.linalg.norm(plane_normal)
            cx = extend_x[0] + (extend_x[1] - extend_x[0]) /2
            cy = extend_y[0] + (extend_y[1] - extend_y[0]) /2
            cz = 1/c * (d- a*cx - b*cy)
            s = 5.0  # scaling of vector length
            line = [[cx, cx + plane_normal[0]*s], [cy, cy + plane_normal[1]*s], [cz, cz + plane_normal[2]*s]]
            plt.append(go.Scatter3d(x=line[0], y=line[1], z=line[2], mode='lines', line=dict(color='black', width=3)))
            plt.append(go.Cone(x=[line[0][1]], y=[line[1][1]], z=[line[2][1]], u=[plane_normal[0]], v=[plane_normal[1]],
                               w=[plane_normal[2]], sizemode='absolute', sizeref=0.3, anchor='tip',
                               colorscale=['rgb(1, 0, 0)', 'rgb(0, 0, 0)'], showscale=False, showlegend=False))

        self.figure.add_traces(plt)

    def add_2d_surface(self,
                       grid: np.ndarray,
                       x_range: tuple = (0, 1.0),
                       y_range: tuple = (0, 1.0),
                       z_offset: float = 0.0) -> None:
        """
        Plot a grid as a 2d surface in the x-y plane
        :param grid: <np.ndarray: x, y> 2d grid
        :param x_range: <tuple: float, float> extend of the grid in x
        :param y_range: <tuple: float, float> extend of the grid in y
        :param z_offset: <float> height offset of the surface
        :return:
        """
        xg = np.linspace(x_range[0], x_range[1], grid.shape[0])
        yg = np.linspace(y_range[0], y_range[1], grid.shape[1])
        colorscale = [ [0, 'rgb(0,0,255)'],  # 0
                       [0.9, 'rgb(255,0, 43)'],  # 100
                       [1., 'rgb(255, 255, 0)']]  # 100000
        # plotly surfaces expect z[y_index, x_index]
        trace = go.Surface(x=xg, y=yg, z=grid.T + z_offset, colorscale=colorscale)
        self.figure.add_traces([trace])

    def add_3d_trajectory(self,
                          trajectory_points: list,
                          color: str = 'darkblue',
                          line_width: int = 2,
                          arrows: bool = True) -> None:
        """
        Add trajectories to plot
        :param trajectory_points: <list: 3, n> trajectories in x, y, z
        :param color: <str> color of each trajectory line
        :param line_width: <int> line width
        :param arrows: <bool> flag, to control plotting of arrows onto trajectories
        """
        xt, yt, zt = np.array(trajectory_points)[:, :3].T
        plt = list()
        plt.append(go.Scatter3d(x=xt, y=yt, z=zt, mode='lines', line=dict(color=color, width=line_width)))
        if arrows:
            # arrow at each trajectory point pointing in the direction of the previous segment
            plt.append(go.Cone(x=xt[1:], y=yt[1:], z=zt[1:], u=np.diff(xt), v=np.diff(yt), w=np.diff(zt),
                               sizemode='absolute', anchor='tip', showscale=False))
        self.figure.add_traces(plt)

    def add_gradient(self, points: np.ndarray,
                     spatial_grad: np.ndarray,
                     color: str = 'purple',
                     line_width: int = 2):
        """
        Plot spatial gradients for given points
        :param points: <np.ndarray: n, 3> points of origin for each gradient
        :param spatial_grad: <np.ndarray: n, 3> gradient for each point
        :param color: <str> color of each trajectory line
        :param line_width: <int> line width
        :return:
        """
        plt = []
        for p, g in zip(points, spatial_grad):
            line = [[p[0], p[0] + g[0]], [p[1], p[1] + g[1]], [p[2], p[2] + g[2]]]
            plt.append(go.Scatter3d(x=line[0], y=line[1], z=line[2], mode='lines',
                                    line=dict(color=color, width=line_width), showlegend=False))
        # add all lines to figure
        self.figure.add_traces(plt)

    def clear_figure(self) -> None:
        """
        Remove all data/plots from figure
        """
        self.figure.data = []

    def remove_axes(self) -> None:
        """
        Hide the 3 axis
        """
        self.figure.update_layout(scene=dict(
            xaxis=dict(showbackground=False, showgrid=False, showticklabels=False, showline=False, showspikes=False,
                       showexponent='none', visible=False),
            yaxis=dict(showbackground=False, showgrid=False, showticklabels=False, showline=False, showspikes=False,
                       showexponent='none', visible=False),
            zaxis=dict(showbackground=False, showgrid=False, showticklabels=False, showline=False, showspikes=False,
                       showexponent='none', visible=False)
        ))

    def set_camera_default(self) -> None:
        """
        Set the camera to a default view point
        """
        camera = dict(up=dict(x=0, y=-1, z=0), center=dict(x=0, y=0, z=0), eye=dict(x=-1.25, y=-1.25, z=-1.25))
        self.figure.update_layout(scene_camera=camera)

    def set_camera_eye(self, eye_x: float = -1.25, eye_y: float = -1.25, eye_z: float = -1.25) -> None:
        """
        Set the eye parameters of the camera
        :param eye_x: <float> camera eye in x dimension
        :param eye_y: <float> camera eye in y dimension
        :param eye_z: <float> camera eye in z dimension
        """
        camera = dict(eye=dict(x=eye_x, y=eye_y, z=eye_z))
        self.figure.update_layout(scene_camera=camera)

    def set_equal_axis_scaling(self) -> None:
        """
        Set all axis of the figure to equal scaling
        """
        self.figure.update_layout(scene_aspectmode='data')

    def write_figure_html(self, filename='my_plot.html') -> None:
        """
        Write the figure to disk
        :param filename: <str> filename of the figure
        """
        os.makedirs(self.file_root, exist_ok=True)
        self.figure.write_html(os.path.join(self.file_root, filename), auto_open=False)


##### some visualization functions

def save_single_image(img: np.ndarray,
                      file_name: str,
                      title: str = '') -> None:
    """
    Save an image (array or PIL image) with an optional title using matplotlib
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.imshow(img)
    ax.set_title(title)
    ax.axis('off')
    fig.savefig(file_name, bbox_inches='tight')
    plt.close(fig)


def draw_segmentation_to_image(image: Image.Image, segm_masks: list, file_name: str = "segm_in_img.png") -> None:
    """
    Draw a list of segmentation masks into a given image
    :param image: <PIL.Image> pillow Image object (RGB)
    :param segm_masks: <list> list of numpy arrays holding the segmentation mask data
    :param file_name: <str> path and name of the output image file
    """
    img_arr = (np.array(image.convert('RGB')) * 0.7).astype(np.uint8)

    # add all segmentation masks in different colors
    for idx, mask in enumerate(segm_masks):
        img_arr[:, :, (idx % 3)][np.asarray(mask) > 0] = 200

    Image.fromarray(img_arr, 'RGB').save(file_name)
