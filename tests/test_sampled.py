import numpy as np
import pytest
from matplotlib import pyplot as plt

import cmap2d as c2d


def _rgb_lut():
    return np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
        ]
    )


def _unit_square_color(cmap, u, v):
    return cmap(u, v, umin=0, umax=1, vmin=0, vmax=1)


def test_make_sampled_cmap_returns_callable_cmap2d():
    cmap = c2d.make_sampled_cmap(_rgb_lut(), name="sampled")

    assert callable(cmap)
    assert isinstance(cmap, c2d.Cmap2D)
    assert isinstance(cmap, c2d.SampledCmap2D)
    assert cmap.name == "sampled"


def test_sampled_rgb_output_shape():
    cmap = c2d.make_sampled_cmap(_rgb_lut())
    U = np.array([[0.0, 1.0], [0.25, 0.75]])
    V = np.array([[0.0, 1.0], [0.75, 0.25]])

    colors = cmap(U, V)

    assert colors.shape == U.shape + (3,)


def test_sampled_rgba_output_shape():
    alpha = np.ones((2, 2, 1))
    cmap = c2d.make_sampled_cmap(np.concatenate([_rgb_lut(), alpha], axis=-1))

    assert _unit_square_color(cmap, 0.5, 0.5).shape == (4,)


def test_sampled_uint8_lut_is_normalized():
    lut = np.array([[[0, 0, 0], [255, 0, 0]], [[0, 0, 255], [255, 255, 255]]], dtype=np.uint8)
    cmap = c2d.make_sampled_cmap(lut)

    np.testing.assert_allclose(_unit_square_color(cmap, 1, 1), [1, 1, 1])


@pytest.mark.parametrize("interpolation", ["nearest", "linear"])
def test_sampled_interpolation_returns_exact_lut_samples_at_corners(interpolation):
    lut = _rgb_lut()
    cmap = c2d.make_sampled_cmap(lut, interpolation=interpolation)

    np.testing.assert_allclose(_unit_square_color(cmap, 0, 0), lut[0, 0])
    np.testing.assert_allclose(_unit_square_color(cmap, 1, 0), lut[0, 1])
    np.testing.assert_allclose(_unit_square_color(cmap, 0, 1), lut[1, 0])
    np.testing.assert_allclose(_unit_square_color(cmap, 1, 1), lut[1, 1])


def test_sampled_linear_center_is_average_of_four_corners():
    lut = _rgb_lut()
    cmap = c2d.make_sampled_cmap(lut, interpolation="linear")

    np.testing.assert_allclose(_unit_square_color(cmap, 0.5, 0.5), lut.mean(axis=(0, 1)))


def test_sampled_origin_lower_maps_first_row_to_low_v():
    lut = _rgb_lut()
    cmap = c2d.make_sampled_cmap(lut, origin="lower")

    np.testing.assert_allclose(_unit_square_color(cmap, 0, 0), lut[0, 0])
    np.testing.assert_allclose(_unit_square_color(cmap, 1, 1), lut[-1, -1])


def test_sampled_origin_upper_maps_first_row_to_high_v():
    lut = _rgb_lut()
    cmap = c2d.make_sampled_cmap(lut, origin="upper")

    np.testing.assert_allclose(_unit_square_color(cmap, 0, 1), lut[0, 0])
    np.testing.assert_allclose(_unit_square_color(cmap, 1, 0), lut[-1, -1])


@pytest.mark.parametrize(
    "lut",
    [
        np.zeros((2, 2)),
        np.zeros((2, 2, 2)),
        np.zeros((1, 2, 3)),
        np.zeros((2, 1, 3)),
    ],
)
def test_sampled_invalid_lut_shapes_raise(lut):
    with pytest.raises(ValueError):
        c2d.make_sampled_cmap(lut)


def test_sampled_invalid_interpolation_raises():
    with pytest.raises(ValueError):
        c2d.make_sampled_cmap(_rgb_lut(), interpolation="cubic")  # type: ignore[arg-type]


def test_sampled_invalid_origin_raises():
    with pytest.raises(ValueError):
        c2d.make_sampled_cmap(_rgb_lut(), origin="middle")  # type: ignore[arg-type]


def test_sample_cmap_returns_square_lut():
    lut = c2d.sample_cmap(c2d.cm.RG, n=16)

    assert lut.shape == (16, 16, 3)


def test_sample_cmap_accepts_rectangular_shape():
    lut = c2d.sample_cmap(c2d.cm.RG, n=(8, 16))

    assert lut.shape == (8, 16, 3)


def test_sample_cmap_round_trip_matches_linear_analytic_map():
    analytic = c2d.cm.RG
    sampled = c2d.make_sampled_cmap(c2d.sample_cmap(analytic, n=16), interpolation="linear")
    U = np.array([0.0, 0.25, 0.5, 1.0])
    V = np.array([1.0, 0.5, 0.25, 0.0])

    np.testing.assert_allclose(
        sampled(U, V, umin=0, umax=1, vmin=0, vmax=1),
        analytic(U, V, umin=0, umax=1, vmin=0, vmax=1),
    )


def test_make_cmap_from_image_reads_matplotlib_png(tmp_path):
    lut = _rgb_lut()
    path = tmp_path / "sample_lut.png"
    plt.imsave(path, lut)

    cmap = c2d.make_cmap_from_image(path, origin="upper")

    np.testing.assert_allclose(_unit_square_color(cmap, 0, 1)[..., :3], lut[0, 0], atol=1 / 255)
