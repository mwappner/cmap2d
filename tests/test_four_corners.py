import numpy as np
import pytest

import cmap2d as c2d
from cmap2d.constructors import color_to_rgb_array


def _make_test_cmap(**kwargs):
    pytest.importorskip("colorspacious")
    return c2d.make_four_corners_cmap(
        c00="black",
        c10="tab:red",
        c01="#0000ff",
        c11=(1.0, 1.0, 1.0),
        **kwargs,
    )


def _unit_square_color(cmap, u, v):
    return cmap(u, v, umin=0, umax=1, vmin=0, vmax=1)


def test_four_corners_cmap_is_callable_and_exported():
    cmap = _make_test_cmap(name="test-four-corners", description="Test cmap")

    assert callable(cmap)
    assert isinstance(cmap, c2d.Cmap2D)
    assert isinstance(cmap, c2d.FourCornersCmap2D)
    assert hasattr(c2d, "make_four_corners_cmap")
    assert cmap.name == "test-four-corners"
    assert cmap.description == "Test cmap"


def test_four_corners_scalar_output_shape():
    cmap = _make_test_cmap()

    assert cmap(0.5, 0.5).shape == (3,)


def test_four_corners_array_output_shape():
    cmap = _make_test_cmap()
    U = np.array([[0.0, 1.0], [0.25, 0.75]])
    V = np.array([[0.0, 1.0], [0.75, 0.25]])

    colors = cmap(U, V)

    assert colors.shape == U.shape + (3,)


def test_four_corners_match_specified_colors():
    cmap = _make_test_cmap()

    np.testing.assert_allclose(_unit_square_color(cmap, 0, 0), color_to_rgb_array("black"), atol=1e-6)
    np.testing.assert_allclose(_unit_square_color(cmap, 1, 0), color_to_rgb_array("tab:red"), atol=1e-6)
    np.testing.assert_allclose(_unit_square_color(cmap, 0, 1), color_to_rgb_array("#0000ff"), atol=1e-6)
    np.testing.assert_allclose(_unit_square_color(cmap, 1, 1), color_to_rgb_array((1.0, 1.0, 1.0)), atol=1e-6)


def test_four_corners_broadcasts_inputs():
    cmap = _make_test_cmap()
    U = np.array([0.0, 0.5, 1.0])
    V = 0.25

    colors = cmap(U, V)

    assert colors.shape == (3, 3)


def test_four_corners_clips_rgb_values_by_default():
    cmap = _make_test_cmap()
    U = np.linspace(0, 1, 8)
    V = np.linspace(0, 1, 8)

    colors = cmap(U[:, None], V[None, :])

    assert colors.min() >= 0
    assert colors.max() <= 1


def test_four_corners_clip_false_is_accepted():
    cmap = _make_test_cmap(clip=False)

    assert cmap(0.25, 0.75).shape == (3,)


def test_four_corners_works_with_existing_mutators():
    cmap = _make_test_cmap()

    assert _unit_square_color(cmap.reversed_u(), 0, 0).shape == (3,)
    assert _unit_square_color(cmap.reversed_v(), 0, 0).shape == (3,)
    assert _unit_square_color(cmap.swapped(), 0, 0).shape == (3,)
    assert _unit_square_color(cmap.lightened(0.25), 0, 0).shape == (3,)
