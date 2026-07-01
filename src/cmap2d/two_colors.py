import numpy as np
from colorspacious import cspace_convert
from matplotlib.colors import to_rgb

# typing imports
from typing import Any, Optional
from numpy.typing import ArrayLike, NDArray

from .base import apply_normalization, CMAP2D

def hex_to_rgb(hex_color: str) -> NDArray:
    """ Convert a hex color string to an RGB tuple with values in the range [0, 1]. """
    hex_color = hex_color.lstrip('#')
    return np.array([int(hex_color[i:i+2], 16) / 255 for i in (0, 2, 4)]) # type: ignore (mypy doesn't realize this is always a 3-tuple)

def ensure_color_array(color: NDArray|str) -> NDArray:
    if isinstance(color, str):
        return hex_to_rgb(color)
    return color

def color_to_rgb_array(color: Any) -> NDArray[np.float64]:
    """Convert any Matplotlib-compatible color to an RGB numpy array in [0, 1].

    Accepts, for example:
    - hex strings: "#3B8BF4"
    - named colors: "red", "black", "white"
    - Tableau colors: "tab:blue"
    - XKCD colors: "xkcd:sky blue"
    - grayscale strings: "0.5"
    - RGB tuples/lists/arrays: (0.2, 0.4, 0.8)
    - RGBA tuples/lists/arrays: (0.2, 0.4, 0.8, 0.5)

    Alpha is ignored.
    """

    return np.asarray(to_rgb(color), dtype=float)

def make_two_colors_cmap(
    color1: NDArray | str,
    color2: NDArray | str,
    *,
    background: NDArray | str = "#000000",
    top_scale: Optional[float] = None,
    clip: bool = True,
    name: Optional[str] = None,
) -> CMAP2D:
    """Create a 2D colormap by adding two color vectors in perceptual space.

    The colors are converted to CIELab. Then color1 and color2 are interpreted
    as vectors away from a background color. U and V scale those two vectors.

    Parameters
    ----------
    color1, color2 : array-like or str
        Basis colors, either RGB arrays in [0, 1] or hex strings.
    background : array-like or str
        Baseline color. Default is black.
    top_scale : float, optional
        Optional scaling applied to the sum of the two perceptual vectors.
        If None, no scaling is applied. If 0.5, then the top-right corner
        becomes roughly the average of the two vectors instead of their sum.
    clip : bool
        If True, clip RGB values to [0, 1]. If False, return raw converted RGB.

    Returns
    -------
    CMAP2D
        A callable cmap(U, V, **kwargs) returning RGB colors with shape U.shape + (3,).
    """

    rgb1 = color_to_rgb_array(color1)
    rgb2 = color_to_rgb_array(color2)
    rgb_bg = color_to_rgb_array(background)

    Lab1 = cspace_convert(rgb1, "sRGB1", "CIELab")
    Lab2 = cspace_convert(rgb2, "sRGB1", "CIELab")
    Lab_bg = cspace_convert(rgb_bg, "sRGB1", "CIELab")

    v1 = Lab1 - Lab_bg
    v2 = Lab2 - Lab_bg

    if top_scale is not None:
        v1 = top_scale * v1
        v2 = top_scale * v2

    def cmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
        U_norm, V_norm = apply_normalization(U, V, **kwargs)

        U_norm = np.asarray(U_norm)
        V_norm = np.asarray(V_norm)
        U_norm, V_norm = np.broadcast_arrays(U_norm, V_norm)

        Lab = (
            Lab_bg
            + U_norm[..., None] * v1
            + V_norm[..., None] * v2
        )

        rgb = cspace_convert(Lab, "CIELab", "sRGB1")

        if clip:
            rgb = np.clip(rgb, 0, 1)

        return rgb

    if name is not None:
        cmap.__name__ = name

    return cmap