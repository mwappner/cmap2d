from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._typing import CMAP2D
from .registry import get_2d_cmap

DEFAULT_POINTS_KWARGS = {
    "s": 8,
    "facecolors": "white",
    "edgecolors": "black",
    "linewidths": 0.5,
    "alpha": 0.8,
}


def extent_from_data(U: ArrayLike, V: ArrayLike, *,
    round_digits: int | None = None, 
    pad_u: float | str = 0.0,
    pad_v: float | str = 0.0,
    ) -> tuple[float, float, float, float]:
    """
    Calculate the extent of the data after rounding if specified.

    `pad_u` and `pad_v` are added in data units to both sides of each axis before rounding.
    """
    U = np.asarray(U)
    V = np.asarray(V)

    umin, umax = np.min(U), np.max(U)
    vmin, vmax = np.min(V), np.max(V)

    # pad
    pad_u = resolve_pad(umin, umax, pad_u)
    pad_v = resolve_pad(vmin, vmax, pad_v)
    umin, umax = umin - pad_u, umax + pad_u
    vmin, vmax = vmin - pad_v, vmax + pad_v

    if round_digits is not None:
        umin, umax = np.round(umin, decimals=round_digits), np.round(umax, decimals=round_digits)
        vmin, vmax = np.round(vmin, decimals=round_digits), np.round(vmax, decimals=round_digits)
    return float(umin), float(umax), float(vmin), float(vmax)


def coerce_points(points) -> NDArray | None:
    if points is None:
        return None

    if isinstance(points, tuple) and len(points) == 2:
        u, v = points
        return np.column_stack([np.ravel(u), np.ravel(v)])

    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (n, 2) or be a tuple (U, V).")
    return points


def points_scatter_kwargs(points_kwargs: dict | None = None) -> dict:
    return {**DEFAULT_POINTS_KWARGS, **(points_kwargs or {})}


def resolve_extent(
    extent: tuple[float, float, float, float] | None,
    points_arr: NDArray | None,
) -> tuple[tuple[float, float, float, float], bool]:
    """ Helper to deterine teh extent based on explicit extent and/or points_arr. 
    Returns the extent and a boolean indicating if it was auto-determined. """
    if extent is not None:
        return extent, False
    if points_arr is not None:
        return extent_from_data(points_arr[:, 0], points_arr[:, 1], pad_u=0.05, pad_v=0.05), False
    return (0, 1, 0, 1), True

def resolve_pad(arrmin: float, arrmax: float, pad: float | str = 0.0) -> float:
    """ Resolve the padding for an array based on the specified pad value, which can be a
    float in data units or a string indicating percentage of the data range.. """

    if isinstance(pad, str):
        if pad.endswith("%"):
            try:
                percentage = float(pad[:-1]) / 100.0
            except ValueError as exc:
                raise ValueError(f"Invalid percentage padding: {pad}") from exc
            data_range = arrmax - arrmin
            return data_range * percentage
        else:
            raise ValueError(f"Invalid padding string: {pad}. Must end with '%' for percentage.")
    elif isinstance(pad, (int, float)):
        return float(pad)
    else:
        raise TypeError(f"Padding must be a float or a string ending with '%', got {type(pad)}.")

def resolve_cmap2d(cmap: CMAP2D | str) -> CMAP2D:
    if isinstance(cmap, str):
        return get_2d_cmap(cmap)
    return cmap
