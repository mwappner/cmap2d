import numpy as np
from matplotlib.colors import Normalize

import cmap2d as c2d
from cmap2d.cmap2d import Cmap2D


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


def test_appearance_transformations_return_new_callable_objects():
    cmap = c2d.get_2d_cmap("RG")

    transformed = [
        cmap.lightened(),
        cmap.darkened(),
        cmap.desaturated(),
        cmap.saturated(),
        cmap.with_alpha(0.5, background="white"),
    ]

    for cmap_variant in transformed:
        assert callable(cmap_variant)
        assert cmap_variant is not cmap
        assert cmap_variant(0.25, 0.75).shape == (3,)

    np.testing.assert_allclose(cmap(0, 0, umin=0, umax=1, vmin=0, vmax=1), [0, 0, 0])


def test_appearance_transformations_preserve_shape_and_rgb_range():
    cmap = c2d.get_2d_cmap("RG")
    u = np.array([[0.0, 0.5], [1.0, 0.25]])
    v = np.array([[0.0, 0.5], [0.25, 1.0]])

    colors = cmap.lightened(0.4).desaturated(0.3)(u, v)

    assert colors.shape == (2, 2, 3)
    assert np.all(colors >= 0)
    assert np.all(colors <= 1)


def test_with_alpha_moves_colors_toward_white_or_black():
    cmap = c2d.get_2d_cmap("RG")
    base = cmap(0.25, 0.75, umin=0, umax=1, vmin=0, vmax=1)

    on_white = cmap.with_alpha(0.5, background="white")(0.25, 0.75, umin=0, umax=1, vmin=0, vmax=1)
    on_black = cmap.with_alpha(0.5, background="black")(0.25, 0.75, umin=0, umax=1, vmin=0, vmax=1)

    np.testing.assert_allclose(on_white, 0.5 * base + 0.5)
    np.testing.assert_allclose(on_black, 0.5 * base)


def test_desaturated_one_produces_grayscale_rgb():
    color = c2d.get_2d_cmap("RG").desaturated(1.0)(1, 0, umin=0, umax=1, vmin=0, vmax=1)

    np.testing.assert_allclose(color[0], color[1])
    np.testing.assert_allclose(color[1], color[2])


class _RGBACmap2D(Cmap2D):
    def _map_normalized(self, U_norm, V_norm):
        return np.stack([U_norm, V_norm, np.zeros_like(U_norm), np.full_like(U_norm, 0.4)], axis=-1)


def test_saturation_preserves_existing_alpha_channel():
    cmap = _RGBACmap2D()

    colors = cmap.desaturated(0.5)([0, 1], [1, 0])

    assert colors.shape == (2, 4)
    np.testing.assert_allclose(colors[..., 3], 0.4)


def test_with_alpha_preserves_existing_alpha_channel():
    cmap = _RGBACmap2D()

    colors = cmap.with_alpha(0.5, background="white")([0, 1], [1, 0])

    assert colors.shape == (2, 4)
    np.testing.assert_allclose(colors[..., 3], 0.4)


def test_invalid_appearance_transform_values_raise():
    cmap = c2d.get_2d_cmap("RG")

    invalid_calls = [
        lambda: cmap.with_alpha(-0.1),
        lambda: cmap.with_alpha(1.1),
        lambda: cmap.lightened(-0.1),
        lambda: cmap.lightened(1.1),
        lambda: cmap.darkened(-0.1),
        lambda: cmap.darkened(1.1),
        lambda: cmap.desaturated(-0.1),
        lambda: cmap.desaturated(1.1),
        lambda: cmap.with_saturation(-0.1),
        lambda: cmap.saturated(-0.1),
    ]

    for call in invalid_calls:
        with np.testing.assert_raises(ValueError):
            call()
