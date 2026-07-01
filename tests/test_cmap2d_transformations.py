import numpy as np
from matplotlib.colors import Normalize

import cmap2d as c2d


def test_get_2d_cmap_returns_cmap2d():
    cmap = c2d.get_2d_cmap("RG")

    assert isinstance(cmap, c2d.Cmap2D)


def test_transformations_return_new_callable_objects_without_mutating_original():
    cmap = c2d.get_2d_cmap("RG")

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
    cmap = c2d.get_2d_cmap("RG")

    np.testing.assert_allclose(cmap(0, 0, umin=0, umax=1, vmin=0, vmax=1), [0, 0, 0])
    np.testing.assert_allclose(cmap(1, 0, umin=0, umax=1, vmin=0, vmax=1), [1, 0, 0])
    np.testing.assert_allclose(cmap(0, 1, umin=0, umax=1, vmin=0, vmax=1), [0, 1, 0])
    np.testing.assert_allclose(cmap.reversed_u()(0, 0, umin=0, umax=1, vmin=0, vmax=1), [1, 0, 0])
    np.testing.assert_allclose(cmap.reversed_v()(0, 0, umin=0, umax=1, vmin=0, vmax=1), [0, 1, 0])
    np.testing.assert_allclose(cmap.swapped()(1, 0, umin=0, umax=1, vmin=0, vmax=1), [0, 1, 0])


def test_stored_extents_and_call_time_overrides():
    cmap = c2d.get_2d_cmap("RG").with_extents(umin=0, umax=10, vmin=0, vmax=5)

    np.testing.assert_allclose(cmap(10, 5), [1, 1, 0])
    np.testing.assert_allclose(cmap(0, 0, umin=-1, umax=1, vmin=-1, vmax=1), [0.5, 0.5, 0])


def test_call_time_extents_override_stored_norms():
    cmap = c2d.get_2d_cmap("RG").with_norms(unorm=Normalize(0, 10), vnorm=Normalize(0, 10))

    np.testing.assert_allclose(cmap(1, 1, umin=0, umax=1, vmin=0, vmax=1), [1, 1, 0])
