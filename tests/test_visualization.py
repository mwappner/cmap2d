import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cmap2d as c2d
from cmap2d._plot_utils import coerce_points, extent_from_data
from cmap2d.visualization import _load_example_polygons


def test_show_2d_cmap_accepts_string_name():
    fig, ax = plt.subplots()

    shown_ax = c2d.show_2d_cmap("RG", ax=ax)

    assert shown_ax is ax
    plt.close(fig)


def test_show_2d_cmap_accepts_points():
    fig, ax = plt.subplots()
    u = np.array([0.0, 0.5, 1.0])
    v = np.array([1.0, 0.5, 0.0])

    shown_ax = c2d.show_2d_cmap(c2d.cm.CY, ax=ax, points=(u, v))

    assert shown_ax is ax
    assert len(ax.collections) == 1
    plt.close(fig)


def test_show_2d_cmap_unit_square_hides_ticks():
    fig, ax = plt.subplots()

    c2d.show_2d_cmap("RG", ax=ax, extent=None, points=None)

    assert len(ax.get_xticks()) == 0
    assert len(ax.get_yticks()) == 0
    plt.close(fig)


def test_add_2d_colorbar_accepts_points():
    fig, ax = plt.subplots()
    u = np.array([0.0, 0.5, 1.0])
    v = np.array([1.0, 0.5, 0.0])

    cax = c2d.add_2d_colorbar(ax, c2d.cm.BY, points=(u, v))

    assert cax.figure is fig
    assert len(cax.collections) == 1
    plt.close(fig)


def test_add_2d_colorbar_unit_square_hides_ticks():
    fig, ax = plt.subplots()

    cax = c2d.add_2d_colorbar(ax, c2d.cm.RG, extent=None, points=None)

    assert len(cax.get_xticks()) == 0
    assert len(cax.get_yticks()) == 0
    plt.close(fig)


def test_extent_from_data_accepts_array_like_inputs():
    assert extent_from_data([0, 1, 2], [-2, -1, 0], round_digits=0) == (0, 2, -2, 0)


def test_coerce_points_accepts_tuple_and_matrix_inputs():
    tuple_points = coerce_points(([0, 1], [2, 3]))
    matrix_points = coerce_points(np.array([[0, 2], [1, 3]]))

    np.testing.assert_allclose(tuple_points, matrix_points)


def test_example_data_loads_successfully():
    polygons, u, v = _load_example_polygons("voronoi_polygons.npz")

    assert len(polygons) == len(u) == len(v)
    assert polygons[0].shape[1] == 2


def test_show_cmap_in_use_scatter_works():
    fig, ax, cbar_ax = c2d.show_cmap_in_use("RG", kind="scatter")

    assert ax.figure is fig
    assert cbar_ax is not None
    plt.close(fig)


def test_show_cmap_in_use_voronoi_works():
    fig, ax, cbar_ax = c2d.show_cmap_in_use("RG", kind="voronoi")

    assert ax.figure is fig
    assert cbar_ax is not None
    plt.close(fig)


def test_show_cmap_in_use_map_works():
    fig, ax, cbar_ax = c2d.show_cmap_in_use("BY", kind="map")

    assert ax.figure is fig
    assert cbar_ax is not None
    plt.close(fig)
