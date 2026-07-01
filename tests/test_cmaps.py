import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

import cmap2d as c2d


def test_named_maps_are_callable_and_return_rgb_or_rgba():
    U = np.array([[0.0, 1.0], [0.5, 0.25]])
    V = np.array([[0.0, 1.0], [0.25, 0.5]])

    for name in c2d.list_2d_cmaps():
        cmap = c2d.get_2d_cmap(name)
        colors = cmap(U, V, umin=0, umax=1, vmin=0, vmax=1)
        assert callable(cmap)
        assert colors.shape[:2] == U.shape
        assert colors.shape[-1] in (3, 4)


def test_get_2d_cmap_and_list_2d_cmaps():
    cmap = c2d.get_2d_cmap("RG")

    assert callable(cmap)
    assert "RG" in c2d.list_2d_cmaps()
    assert "GR" in c2d.list_2d_cmaps()
    assert len(c2d.list_2d_cmaps()) > 0


def test_reversed_name_lookup_still_works():
    rg = c2d.get_2d_cmap("RG")
    gr = c2d.get_2d_cmap("GR")

    assert gr.name == "GR"
    np.testing.assert_allclose(
        gr(1, 0, umin=0, umax=1, vmin=0, vmax=1),
        rg(0, 1, umin=0, umax=1, vmin=0, vmax=1),
    )


def test_get_2d_cmap_returns_fresh_objects():
    assert c2d.get_2d_cmap("GB") is not c2d.get_2d_cmap("GB")


def test_cm_namespace_is_lazy_and_uses_reversed_aliases():
    assert callable(c2d.cm.GB)
    assert callable(c2d.cm.BG)
    assert c2d.cm.GB is not c2d.cm.GB
    assert "GB" in dir(c2d.cm)
    assert "BG" in dir(c2d.cm)


def test_cm_namespace_unknown_names_raise_attribute_error():
    with pytest.raises(AttributeError):
        _ = c2d.cm.DOES_NOT_EXIST


def test_describe_2d_cmap_supports_aliases():
    assert c2d.describe_2d_cmap("GB") == "Map U to green and V to blue."
    assert c2d.describe_2d_cmap("BG") == "Alias of 'GB' with U and V axes swapped."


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
