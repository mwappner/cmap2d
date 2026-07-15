from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from typing import Literal, Optional

import numpy as np
from numpy.typing import NDArray

from ._typing import CMAP2D
from .cmap2d import Cmap2D

Interpolation = Literal["nearest", "linear"]
Origin = Literal["lower", "upper"]


@dataclass(frozen=True, kw_only=True)
class SampledCmap2D(Cmap2D):
    """Callable 2D colormap backed by a sampled image/LUT.

    A ``SampledCmap2D`` maps two scalar coordinates, ``U`` and ``V``, to RGB or
    RGBA colors by sampling a lookup table. Instances are callable:

        colors = cmap(U, V)

    ``U`` and ``V`` may be scalars or array-like objects. They are normalized
    independently to the unit interval before being mapped to colors. Inputs are
    broadcast against each other, and the output has shape
    ``broadcast(U, V).shape + (3,)`` or ``broadcast(U, V).shape + (4,)``,
    depending on the number of channels in the lookup table.

    The lookup table has shape ``(n_v, n_u, 3)`` or ``(n_v, n_u, 4)``. The first
    axis is the V direction, the second axis is the U direction, and the last axis
    contains RGB or RGBA channels.

    Origin convention
    -----------------
    If ``origin='lower'``, the first row of the LUT corresponds to ``V=0``.
    If ``origin='upper'``, the first row of the LUT corresponds to ``V=1``. This is
    the usual convention for image files.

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
        RGB or RGBA colors with shape ``broadcast(U, V).shape + (channels,)``.

    Construction Parameters
    -----------------------
    lut : array-like
        Lookup table with shape ``(n_v, n_u, 3)`` or ``(n_v, n_u, 4)``. Float LUTs
        are interpreted as values in ``[0, 1]``. ``uint8`` LUTs are converted from
        ``[0, 255]`` to ``[0, 1]``.
    interpolation : {'nearest', 'linear'}, default: 'linear'
        Sampling method.
    origin : {'lower', 'upper'}, default: 'lower'
        Whether the first LUT row corresponds to low V or high V.
    clip : bool, default: True
        If True, clip LUT values to the displayable interval ``[0, 1]`` during
        construction.
    name : str, optional
        Human-readable colormap name.
    description : str, optional
        Short user-facing description of the colormap.

    Notes
    -----
    This class does not require SciPy. Linear interpolation is implemented as
    bilinear interpolation in NumPy.

    Colormap objects are immutable. Methods such as ``with_extents()``,
    ``with_norms()``, ``swapped()``, ``reversed_u()``, and ``reversed_v()`` return
    new colormap objects and leave the original unchanged.
    """

    lut: NDArray
    interpolation: Interpolation = "linear"
    origin: Origin = "lower"
    clip: bool = True

    def __post_init__(self) -> None:
        lut = np.asarray(self.lut)
        if lut.ndim != 3:
            raise ValueError("lut must have shape (n_v, n_u, 3) or (n_v, n_u, 4).")
        if lut.shape[-1] not in {3, 4}:
            raise ValueError("lut must have 3 RGB channels or 4 RGBA channels.")
        if lut.shape[0] < 2 or lut.shape[1] < 2:
            raise ValueError("lut must have at least 2 samples along both V and U.")
        if self.interpolation not in {"nearest", "linear"}:
            raise ValueError("interpolation must be 'nearest' or 'linear'.")
        if self.origin not in {"lower", "upper"}:
            raise ValueError("origin must be 'lower' or 'upper'.")

        if lut.dtype == np.uint8:
            lut = lut.astype(np.float64) / 255
        else:
            lut = lut.astype(np.float64)

        if self.clip:
            lut = np.clip(lut, 0, 1)

        object.__setattr__(self, "lut", lut)

    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        n_v, n_u, _ = self.lut.shape
        x = np.clip(U_norm * (n_u - 1), 0, n_u - 1)
        if self.origin == "lower":
            y = V_norm * (n_v - 1)
        else:
            y = (1 - V_norm) * (n_v - 1)
        y = np.clip(y, 0, n_v - 1)

        if self.interpolation == "nearest":
            xi = np.rint(x).astype(int)
            yi = np.rint(y).astype(int)
            return self.lut[yi, xi]

        return self._map_linear(x, y)

    def _map_linear(self, x: NDArray, y: NDArray) -> NDArray:
        n_v, n_u, _ = self.lut.shape
        x0 = np.floor(x).astype(int)
        y0 = np.floor(y).astype(int)
        x1 = np.clip(x0 + 1, 0, n_u - 1)
        y1 = np.clip(y0 + 1, 0, n_v - 1)

        wx = x - x0
        wy = y - y0

        c00 = self.lut[y0, x0]
        c10 = self.lut[y0, x1]
        c01 = self.lut[y1, x0]
        c11 = self.lut[y1, x1]

        return (
            (1 - wx)[..., None] * (1 - wy)[..., None] * c00
            + wx[..., None] * (1 - wy)[..., None] * c10
            + (1 - wx)[..., None] * wy[..., None] * c01
            + wx[..., None] * wy[..., None] * c11
        )


def make_sampled_cmap(
    lut: NDArray,
    *,
    interpolation: Interpolation = "linear",
    origin: Origin = "lower",
    clip: bool = True,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> Cmap2D:
    """Create a 2D colormap from a sampled image/LUT.

    The lookup table must have shape ``(n_v, n_u, 3)`` or ``(n_v, n_u, 4)``.
    Axis 0 is the V direction, axis 1 is the U direction, and the final axis is
    RGB or RGBA channels. Float LUTs are interpreted as values in ``[0, 1]``;
    ``uint8`` LUTs are converted from ``[0, 255]``.

    Parameters
    ----------
    lut : array-like
        Lookup table to sample.
    interpolation : {'nearest', 'linear'}, default: 'linear'
        Sampling method.
    origin : {'lower', 'upper'}, default: 'lower'
        Whether the first LUT row corresponds to low V or high V.
    clip : bool, default: True
        If True, clip LUT values to ``[0, 1]`` during construction.
    name : str, optional
        Human-readable colormap name.
    description : str, optional
        Short user-facing description of the colormap.

    Returns
    -------
    Cmap2D
        A callable sampled 2D colormap.
    """
    return SampledCmap2D(
        lut=lut,
        interpolation=interpolation,
        origin=origin,
        clip=clip,
        name=name,
        description=description,
    )


def make_cmap_from_image(
    path: str | PathLike,
    *,
    interpolation: Interpolation = "linear",
    origin: Origin = "upper",
    clip: bool = True,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> Cmap2D:
    """Create a sampled 2D colormap from an image file.

    Images are read with ``matplotlib.image.imread`` and then passed to
    ``make_sampled_cmap``. The default ``origin='upper'`` matches normal image
    files, whose first row is the top of the image.
    """
    import matplotlib.image as mpimg

    lut = mpimg.imread(path) # type: ignore[no-untyped-call]
    return make_sampled_cmap(
        lut,
        interpolation=interpolation,
        origin=origin,
        clip=clip,
        name=name,
        description=description,
    )


def sample_cmap(
    cmap: CMAP2D | str,
    *,
    n: int | tuple[int, int] = 256,
    origin: Origin = "lower",
    **cmap_kwargs,
) -> NDArray:
    """Sample a 2D colormap into a LUT with shape ``(n_v, n_u, channels)``.

    If ``n`` is an integer, the output has shape ``(n, n, channels)``. If ``n``
    is a tuple, it is interpreted as ``(n_v, n_u)`` to match the LUT convention.
    For ``origin='lower'``, the first row corresponds to ``V=0``. For
    ``origin='upper'``, the first row corresponds to ``V=1``.
    """
    from .registry import get_2d_cmap

    cmap = get_2d_cmap(cmap) if isinstance(cmap, str) else cmap
    n_v, n_u = _resolve_sample_shape(n)
    if origin not in {"lower", "upper"}:
        raise ValueError("origin must be 'lower' or 'upper'.")

    u = np.linspace(0, 1, n_u)
    v = np.linspace(0, 1, n_v)
    if origin == "upper":
        v = v[::-1]

    U, V = np.meshgrid(u, v)
    return np.asarray(cmap(U, V, **cmap_kwargs))


def save_cmap_image(
    cmap: CMAP2D | str,
    path: str | PathLike,
    *,
    n: int | tuple[int, int] = 256,
    origin: Origin = "upper",
    **cmap_kwargs,
) -> None:
    """Save a 2D colormap to a PNG image.

    The default ``origin='upper'`` is intended for normal image viewers: U
    increases left to right and V increases bottom to top in the displayed image.
    """
    import matplotlib.pyplot as plt

    lut = sample_cmap(cmap, n=n, origin=origin, **cmap_kwargs)
    plt.imsave(path, lut)


def _resolve_sample_shape(n: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(n, int):
        n_v = n_u = n
    else:
        if len(n) != 2:
            raise ValueError("n must be an int or a tuple of (n_v, n_u).")
        n_v, n_u = n

    if n_v < 2 or n_u < 2:
        raise ValueError("n must specify at least 2 samples along both V and U.")
    return n_v, n_u
