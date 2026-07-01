from dataclasses import dataclass, field

import numpy as np
from matplotlib.colors import to_rgb

# typing imports
from typing import Any, Optional
from numpy.typing import ArrayLike, NDArray

from .base import CMAP2D
from .cmap2d import Cmap2D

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

@dataclass(frozen=True, kw_only=True)
class TwoColorsCmap2D(Cmap2D):
    """Create a 2D colormap by adding two color vectors in perceptual space.

    The colors are converted to CIELab. Then color_u and color_v are interpreted
    as vectors away from a background color. U and V scale those two vectors.

    Parameters
    ----------
    color_u, color_v : array-like or str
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

    color_u: Any
    color_v: Any
    background: Any = "#000000"
    top_scale: Optional[float] = None
    clip: bool = True
    _Lab_bg: NDArray = field(init=False, repr=False)
    _v1: NDArray = field(init=False, repr=False)
    _v2: NDArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from colorspacious import cspace_convert

        rgb_u = color_to_rgb_array(self.color_u)
        rgb_v = color_to_rgb_array(self.color_v)
        rgb_bg = color_to_rgb_array(self.background)

        Lab_u = cspace_convert(rgb_u, "sRGB1", "CIELab")
        Lab_v = cspace_convert(rgb_v, "sRGB1", "CIELab")
        Lab_bg = cspace_convert(rgb_bg, "sRGB1", "CIELab")

        v1 = Lab_u - Lab_bg
        v2 = Lab_v - Lab_bg

        if self.top_scale is not None:
            v1 = self.top_scale * v1
            v2 = self.top_scale * v2

        object.__setattr__(self, "_Lab_bg", Lab_bg)
        object.__setattr__(self, "_v1", v1)
        object.__setattr__(self, "_v2", v2)

    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        from colorspacious import cspace_convert

        Lab = (
            self._Lab_bg
            + U_norm[..., None] * self._v1
            + V_norm[..., None] * self._v2
        )

        rgb = cspace_convert(Lab, "CIELab", "sRGB1")

        if self.clip:
            rgb = np.clip(rgb, 0, 1)

        return rgb


def make_two_colors_cmap(
    color_u: NDArray | str,
    color_v: NDArray | str,
    *,
    background: NDArray | str = "#000000",
    top_scale: Optional[float] = None,
    clip: bool = True,
    name: Optional[str] = None,
) -> CMAP2D:
    """Create a 2D colormap by adding two color vectors in perceptual space.

    The colors are converted to CIELab. Then color_u and color_v are interpreted
    as vectors away from a background color. U and V scale those two vectors.

    Parameters
    ----------
    color_u, color_v : array-like or str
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

    return TwoColorsCmap2D(
        color_u=color_u,
        color_v=color_v,
        background=background,
        top_scale=top_scale,
        clip=clip,
        name=name,
    )
