import numpy as np
import pytest

import cmap2d as c2d


def test_two_colors_cmap_is_callable_and_returns_valid_shape():
    pytest.importorskip("colorspacious")

    U = np.array([[0.0, 1.0], [0.5, 0.25]])
    V = np.array([[0.0, 1.0], [0.25, 0.5]])
    cmap = c2d.make_two_colors_cmap("tab:blue", "tab:orange")
    colors = cmap(U, V)

    assert callable(cmap)
    assert isinstance(cmap, c2d.Cmap2D)
    assert colors.shape == U.shape + (3,)
    assert np.isfinite(colors).all()
    assert colors.min() >= 0
    assert colors.max() <= 1


def test_two_colors_transformations_work():
    pytest.importorskip("colorspacious")

    cmap = c2d.make_two_colors_cmap("tab:blue", "tab:orange")

    assert cmap.swapped()(0, 1).shape == (3,)
