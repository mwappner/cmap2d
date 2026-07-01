import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

import cmap2d as c2d
from cmap2d.cmaps_2d import CMAPS


def test_named_maps_are_callable_and_return_rgb_or_rgba():
    U = np.array([[0.0, 1.0], [0.5, 0.25]])
    V = np.array([[0.0, 1.0], [0.25, 0.5]])

    for cmap in CMAPS.values():
        colors = cmap(U, V, umin=0, umax=1, vmin=0, vmax=1)
        assert callable(cmap)
        assert colors.shape[:2] == U.shape
        assert colors.shape[-1] in (3, 4)


def test_get_2d_cmap_and_list_2d_cmaps():
    cmap = c2d.get_2d_cmap("RG")

    assert callable(cmap)
    assert "RG" in c2d.list_2d_cmaps()
    assert len(c2d.list_2d_cmaps()) > 0


def test_reversed_name_lookup_still_works():
    assert c2d.get_2d_cmap("GR") is c2d.get_2d_cmap("RG")


def test_show_2d_cmap_accepts_cmap2d_object():
    fig, ax = plt.subplots()
    shown_ax = c2d.show_2d_cmap(c2d.get_2d_cmap("RG"), ax=ax)

    assert shown_ax is ax
    plt.close(fig)


def test_show_2d_cmap_accepts_norm_kwargs():
    fig, ax = plt.subplots()
    shown_ax = c2d.show_2d_cmap(
        c2d.get_2d_cmap("RG"),
        ax=ax,
        unorm=Normalize(0, 1),
        vnorm=Normalize(0, 1),
    )

    assert shown_ax is ax
    plt.close(fig)


def test_add_2d_colorbar_accepts_cmap2d_object():
    fig, ax = plt.subplots()
    cax = c2d.add_2d_colorbar(ax, c2d.get_2d_cmap("RG"))

    assert cax.figure is fig
    plt.close(fig)


def test_add_2d_colorbar_accepts_norm_kwargs():
    fig, ax = plt.subplots()
    cax = c2d.add_2d_colorbar(
        ax,
        c2d.get_2d_cmap("RG"),
        unorm=Normalize(0, 1),
        vnorm=Normalize(0, 1),
    )

    assert cax.figure is fig
    plt.close(fig)
