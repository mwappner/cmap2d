from dataclasses import dataclass, field

# typing imports
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray

from . import _color_utils
from ._typing import CMAP2D
from .cmap2d import Cmap2D


def hex_to_rgb(hex_color: str) -> NDArray:
    """ Convert a hex color string to an RGB tuple with values in the range [0, 1]. """
    return _color_utils.hex_to_rgb(hex_color)


def ensure_color_array(color: NDArray | str) -> NDArray:
    if isinstance(color, str):
        return hex_to_rgb(color)
    return color


def color_to_rgb_array(color: Any) -> NDArray[np.float64]:
    """Convert any Matplotlib-compatible color to an RGB numpy array in [0, 1].

    Accepts, for example:
    - hex strings: "#3B8BF4" or "3B8BF4"
    - named colors: "red", "black", "white"
    - Tableau colors: "tab:blue"
    - XKCD colors: "xkcd:sky blue"
    - grayscale strings: "0.5"
    - RGB tuples/lists/arrays: (0.2, 0.4, 0.8)
    - RGBA tuples/lists/arrays: (0.2, 0.4, 0.8, 0.5)

    Alpha is ignored.
    """
    return _color_utils.color_to_rgb_array(color)


@dataclass(frozen=True, kw_only=True)
class TwoColorsCmap2D(Cmap2D):
    """Callable 2D colormap built from two perceptual color vectors.

    A ``TwoColorsCmap2D`` maps two scalar coordinates, ``U`` and ``V``, to RGB
    colors. Instances are callable:

        colors = cmap(U, V)

    ``U`` and ``V`` may be scalars or array-like objects. They are normalized
    independently to the unit interval before being mapped to colors. Inputs are
    broadcast against each other, and the output has shape
    ``broadcast(U, V).shape + (3,)``.

    The colormap is constructed by converting ``color_u``, ``color_v``, and
    ``background`` to CIELab. ``color_u`` and ``color_v`` are interpreted as
    vectors away from the background color. Normalized U and V scale those vectors,
    and the result is converted back to sRGB.

    Calling
    -------
    cmap(U, V, *, unorm=None, vnorm=None, umin=None, umax=None,
        vmin=None, vmax=None)

    U, V : array-like
        Values to map to colors.
    unorm, vnorm : matplotlib.colors.Normalize, optional
        Call-time normalizers for U and V. These override stored normalization
        defaults for the corresponding coordinate.
    umin, umax, vmin, vmax : float, optional
        Call-time normalization extents. These override stored extent defaults for
        the corresponding coordinate.

    Returns
    -------
    numpy.ndarray
        RGB colors with shape ``broadcast(U, V).shape + (3,)``.

    Construction Parameters
    -----------------------
    color_u, color_v : color-like
        Basis colors for the U and V axes. Any Matplotlib-compatible color is
        accepted, including hex strings, named colors, grayscale strings, RGB
        tuples, and RGBA tuples. Alpha values are ignored.
    background : color-like, default: "#000000"
        Baseline color from which the two color vectors are computed.
    top_scale : float, optional
        Optional scaling applied to both perceptual color vectors. If ``None``, no
        scaling is applied. If ``0.5``, the top-right corner becomes roughly the
        average of the two color vectors instead of their full sum.
    clip : bool, default: True
        If True, clip converted RGB values to the displayable interval ``[0, 1]``.
        If False, return the raw converted RGB values.
    name : str, optional
        Human-readable colormap name.
    description : str, optional
        Short user-facing description of the colormap.
    umin, umax : float, optional
        Stored default extent for the U coordinate.
    vmin, vmax : float, optional
        Stored default extent for the V coordinate.
    unorm, vnorm : matplotlib.colors.Normalize, optional
        Stored default normalizers for U and V.

    Notes
    -----
    This class requires ``colorspacious`` for CIELab conversion.

    Colormap objects are immutable. Methods such as ``with_extents()``,
    ``with_norms()``, ``swapped()``, ``reversed_u()``, and ``reversed_v()`` return
    new colormap objects and leave the original unchanged.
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


@dataclass(frozen=True, kw_only=True)
class FourCornersCmap2D(Cmap2D):
    """Callable 2D colormap built from four corner colors.

    A ``FourCornersCmap2D`` maps two scalar coordinates, ``U`` and ``V``, to RGB
    colors. Instances are callable:

        colors = cmap(U, V)

    ``U`` and ``V`` may be scalars or array-like objects. They are normalized
    independently to the unit interval before being mapped to colors. Inputs are
    broadcast against each other, and the output has shape
    ``broadcast(U, V).shape + (3,)``.

    The colormap is constructed by assigning colors to the four corners of the
    ``(U, V)`` unit square and bilinearly interpolating between them in CIELab
    space.

    Corner convention
    -----------------
    c00
        Color at ``U=0, V=0``; bottom-left corner.
    c10
        Color at ``U=1, V=0``; bottom-right corner.
    c01
        Color at ``U=0, V=1``; top-left corner.
    c11
        Color at ``U=1, V=1``; top-right corner.

    Calling
    -------
    cmap(U, V, *, unorm=None, vnorm=None, umin=None, umax=None,
        vmin=None, vmax=None)

    U, V : array-like
        Values to map to colors.
    unorm, vnorm : matplotlib.colors.Normalize, optional
        Call-time normalizers for U and V. These override stored normalization
        defaults for the corresponding coordinate.
    umin, umax, vmin, vmax : float, optional
        Call-time normalization extents. These override stored extent defaults for
        the corresponding coordinate.

    Returns
    -------
    numpy.ndarray
        RGB colors with shape ``broadcast(U, V).shape + (3,)``.

    Construction Parameters
    -----------------------
    c00, c10, c01, c11 : color-like
        Corner colors. Any Matplotlib-compatible color is accepted, including hex
        strings, named colors, grayscale strings, RGB tuples, and RGBA tuples.
        Alpha values are ignored.
    clip : bool, default: True
        If True, clip converted RGB values to the displayable interval ``[0, 1]``.
        If False, return the raw converted RGB values.
    name : str, optional
        Human-readable colormap name.
    description : str, optional
        Short user-facing description of the colormap.
    umin, umax : float, optional
        Stored default extent for the U coordinate.
    vmin, vmax : float, optional
        Stored default extent for the V coordinate.
    unorm, vnorm : matplotlib.colors.Normalize, optional
        Stored default normalizers for U and V.

    Notes
    -----
    This class requires ``colorspacious`` for CIELab conversion.

    Colormap objects are immutable. Methods such as ``with_extents()``,
    ``with_norms()``, ``swapped()``, ``reversed_u()``, and ``reversed_v()`` return
    new colormap objects and leave the original unchanged.
    """

    c00: Any
    c10: Any
    c01: Any
    c11: Any
    clip: bool = True
    _Lab00: NDArray = field(init=False, repr=False)
    _Lab10: NDArray = field(init=False, repr=False)
    _Lab01: NDArray = field(init=False, repr=False)
    _Lab11: NDArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from colorspacious import cspace_convert

        rgb00 = color_to_rgb_array(self.c00)
        rgb10 = color_to_rgb_array(self.c10)
        rgb01 = color_to_rgb_array(self.c01)
        rgb11 = color_to_rgb_array(self.c11)

        Lab00 = cspace_convert(rgb00, "sRGB1", "CIELab")
        Lab10 = cspace_convert(rgb10, "sRGB1", "CIELab")
        Lab01 = cspace_convert(rgb01, "sRGB1", "CIELab")
        Lab11 = cspace_convert(rgb11, "sRGB1", "CIELab")

        object.__setattr__(self, "_Lab00", Lab00)
        object.__setattr__(self, "_Lab10", Lab10)
        object.__setattr__(self, "_Lab01", Lab01)
        object.__setattr__(self, "_Lab11", Lab11)

    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        from colorspacious import cspace_convert

        U = U_norm[..., None]
        V = V_norm[..., None]

        Lab = (
            (1 - U) * (1 - V) * self._Lab00
            + U * (1 - V) * self._Lab10
            + (1 - U) * V * self._Lab01
            + U * V * self._Lab11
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
    """Create a 2D colormap from two perceptual color vectors.

    The colors are converted to CIELab. ``color_u`` and ``color_v`` are interpreted
    as vectors away from a background color. The returned colormap maps normalized U
    and V coordinates by scaling those two vectors, adding them to the background,
    and converting the result back to sRGB.

    The returned object is callable:

        colors = cmap(U, V)

    ``U`` and ``V`` may be scalars or array-like objects. They are normalized
    independently to the unit interval before being mapped to colors.

    Parameters
    ----------
    color_u, color_v : color-like
        Basis colors for the U and V axes. Any Matplotlib-compatible color is
        accepted, including hex strings, named colors, grayscale strings, RGB
        tuples, and RGBA tuples. Alpha values are ignored.
    background : color-like, default: "#000000"
        Baseline color from which the two color vectors are computed.
    top_scale : float, optional
        Optional scaling applied to both perceptual color vectors. If ``None``, no
        scaling is applied. If ``0.5``, the top-right corner becomes roughly the
        average of the two color vectors instead of their full sum.
    clip : bool, default: True
        If True, clip converted RGB values to the displayable interval ``[0, 1]``.
        If False, return the raw converted RGB values.
    name : str, optional
        Human-readable colormap name.

    Returns
    -------
    Cmap2D
        A callable 2D colormap returning RGB colors with shape
        ``broadcast(U, V).shape + (3,)``.

    Notes
    -----
    This constructor requires ``colorspacious`` for CIELab conversion.
    """

    return TwoColorsCmap2D(
        color_u=color_u,
        color_v=color_v,
        background=background,
        top_scale=top_scale,
        clip=clip,
        name=name,
    )


def make_four_corners_cmap(
    c00: Any,
    c10: Any,
    c01: Any,
    c11: Any,
    *,
    clip: bool = True,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> CMAP2D:
    """Create a 2D colormap from four corner colors.

    The colors are converted to CIELab and assigned to the four corners of the
    ``(U, V)`` unit square. The returned colormap maps normalized U and V
    coordinates by bilinearly interpolating between the four corner colors in
    CIELab space and converting the result back to sRGB.

    The returned object is callable:

        colors = cmap(U, V)

    ``U`` and ``V`` may be scalars or array-like objects. They are normalized
    independently to the unit interval before being mapped to colors.

    Corner convention
    -----------------
    c00
        Color at ``U=0, V=0``; bottom-left corner.
    c10
        Color at ``U=1, V=0``; bottom-right corner.
    c01
        Color at ``U=0, V=1``; top-left corner.
    c11
        Color at ``U=1, V=1``; top-right corner.

    Parameters
    ----------
    c00, c10, c01, c11 : color-like
        Corner colors. Any Matplotlib-compatible color is accepted, including hex
        strings, named colors, grayscale strings, RGB tuples, and RGBA tuples.
        Alpha values are ignored.
    clip : bool, default: True
        If True, clip converted RGB values to the displayable interval ``[0, 1]``.
        If False, return the raw converted RGB values.
    name : str, optional
        Human-readable colormap name.
    description : str, optional
        Short user-facing description of the colormap.

    Returns
    -------
    Cmap2D
        A callable 2D colormap returning RGB colors with shape
        ``broadcast(U, V).shape + (3,)``.

    Notes
    -----
    This constructor requires ``colorspacious`` for CIELab conversion.
    """

    return FourCornersCmap2D(
        c00=c00,
        c10=c10,
        c01=c01,
        c11=c11,
        clip=clip,
        name=name,
        description=description,
    )
