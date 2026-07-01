import matplotlib
import numpy as np
import pytest
from matplotlib.colors import Normalize

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cmap2d import Cmap2D, add_2d_colorbar, get_2d_cmap, make_two_colors_cmap, show_2d_cmap
from cmap2d.cmaps_2d import CMAPS


def test_named_maps_are_callable_and_return_rgb():
    U = np.array([0.0, 1.0])
    V = np.array([0.0, 1.0])

    for cmap in CMAPS.values():
        colors = cmap(U, V, umin=0, umax=1, vmin=0, vmax=1)
        assert callable(cmap)
        assert colors.shape == (2, 3)


def test_get_2d_cmap_returns_cmap2d_and_reversed_lookup_still_works():
    cmap = get_2d_cmap("RG")

    assert isinstance(cmap, Cmap2D)
    assert get_2d_cmap("GR") is cmap


def test_transformations_return_new_callable_objects_without_mutating_original():
    cmap = get_2d_cmap("RG")

    swapped = cmap.swapped()
    reversed_u = cmap.reversed_u()
    reversed_v = cmap.reversed_v()

    assert callable(swapped)
    assert callable(reversed_u)
    assert callable(reversed_v)
    assert swapped is not cmap
    assert reversed_u is not cmap
    assert reversed_v is not cmap
    assert cmap(0, 0, umin=0, umax=1, vmin=0, vmax=1).tolist() == [0, 0, 0]


def test_transformations_happen_in_normalized_coordinates():
    cmap = get_2d_cmap("RG")

    np.testing.assert_allclose(cmap(0, 0, umin=0, umax=1, vmin=0, vmax=1), [0, 0, 0])
    np.testing.assert_allclose(cmap(1, 0, umin=0, umax=1, vmin=0, vmax=1), [1, 0, 0])
    np.testing.assert_allclose(cmap(0, 1, umin=0, umax=1, vmin=0, vmax=1), [0, 1, 0])
    np.testing.assert_allclose(cmap.reversed_u()(0, 0, umin=0, umax=1, vmin=0, vmax=1), [1, 0, 0])
    np.testing.assert_allclose(cmap.reversed_v()(0, 0, umin=0, umax=1, vmin=0, vmax=1), [0, 1, 0])
    np.testing.assert_allclose(cmap.swapped()(1, 0, umin=0, umax=1, vmin=0, vmax=1), [0, 1, 0])


def test_stored_extents_and_call_time_overrides():
    cmap = get_2d_cmap("RG").with_extents(umin=0, umax=10, vmin=0, vmax=5)

    np.testing.assert_allclose(cmap(10, 5), [1, 1, 0])
    np.testing.assert_allclose(cmap(0, 0, umin=-1, umax=1, vmin=-1, vmax=1), [0.5, 0.5, 0])


def test_call_time_extents_override_stored_norms():
    cmap = get_2d_cmap("RG").with_norms(unorm=Normalize(0, 10), vnorm=Normalize(0, 10))

    np.testing.assert_allclose(cmap(1, 1, umin=0, umax=1, vmin=0, vmax=1), [1, 1, 0])


def test_two_colors_cmap_is_cmap2d_and_can_be_swapped():
    pytest.importorskip("colorspacious")
    cmap = make_two_colors_cmap("tab:blue", "tab:orange")

    assert isinstance(cmap, Cmap2D)
    assert cmap(0, 0).shape == (3,)
    assert cmap.swapped()(0, 1).shape == (3,)


def test_plot_helpers_accept_cmap2d_objects():
    cmap = get_2d_cmap("RG")
    fig, ax = plt.subplots()

    shown_ax = show_2d_cmap(cmap, ax=ax)
    cax = add_2d_colorbar(ax, cmap)

    assert shown_ax is ax
    assert cax.figure is fig
    plt.close(fig)
