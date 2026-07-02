import math
from typing import  Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from ._plot_utils import (
    coerce_points,
    points_scatter_kwargs,
    resolve_extent,
    resolve_cmap2d,
)
from ._typing import CMAP2D
from .registry import get_2d_cmap, list_2d_cmaps


def show_2d_cmap(
    cmap: CMAP2D | str,
    ax: Optional[Axes] = None,
    *,
    n: int = 128,
    extent: tuple[float, float, float, float] | None = None,
    points=None,
    points_kwargs=None,
    xlabel: str = "U",
    ylabel: str = "V",
    title: Optional[str] = None,
    origin: str = "lower",
    **cmap_kwargs,
):
    """ Plot a 2D colormap on a square, using coordinates as values. The result can be used as a colorbar of sorts.
    
    Parameters
    ----------
    cmap_func : function
        A function or Cmap2D object that takes in two 1D arrays and returns a 1D array of colors values.
    ax : matplotlib.axes.Axes, optional
        The axes to plot on. If None, a new figure and axes will be created.
    """

    cmap = resolve_cmap2d(cmap)
    points_arr = coerce_points(points)
    extent, hide_ticks = resolve_extent(extent, points_arr)

    # Create a 2D array of values
    umin, umax, vmin, vmax = extent
    x = np.linspace(umin, umax, n)
    y = np.linspace(vmin, vmax, n)
    X, Y = np.meshgrid(x, y)

    norm_kwargs = dict(cmap_kwargs)
    if norm_kwargs.get("unorm") is None:
        norm_kwargs.setdefault("umin", umin)
        norm_kwargs.setdefault("umax", umax)
    if norm_kwargs.get("vnorm") is None:
        norm_kwargs.setdefault("vmin", vmin)
        norm_kwargs.setdefault("vmax", vmax)

    c = cmap(X.flatten(), Y.flatten(), **norm_kwargs)

    # Reshape the first axis into a 2D array, leave the second axis as is (color channels)
    c = c.reshape(X.shape + (-1,))

    # Plot the colormap
    if ax is None:
        _, ax = plt.subplots()
    ax.imshow(c, extent=extent, origin=origin) # type: ignore (we are restricting the type of `origin`)
    if points_arr is not None:
        ax.scatter(points_arr[:, 0], points_arr[:, 1], **points_scatter_kwargs(points_kwargs))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title if title is not None else getattr(cmap, "__name__", cmap.__class__.__name__))
    if hide_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    return ax


def show_2d_cmaps(cmaps=None, names=None, *, n=128, ncols=4, figsize=None, **cmap_kwargs):
    """Show a grid of 2D colormaps."""

    if cmaps is None:
        names = list_2d_cmaps() if names is None else names
        cmaps = [get_2d_cmap(name) for name in names]
    elif names is None:
        names = [getattr(cmap, "name", None) or getattr(cmap, "__name__", cmap.__class__.__name__) for cmap in cmaps]

    cmaps = list(cmaps)
    names = list(names)

    ncols = min(ncols, len(cmaps))
    nrows = math.ceil(len(cmaps) / ncols)
    if figsize is None:
        figsize = (3 * ncols, 3 * nrows)

    fig, axs = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    x = np.linspace(0, 1, n)
    y = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, y)

    for ax, cmap, name in zip(axs.flat, cmaps, names, strict=False):
        c = cmap(X, Y, **cmap_kwargs)
        ax.imshow(c, extent=(0, 1, 0, 1), origin='lower')
        ax.set_xlabel('U')
        ax.set_ylabel('V')
        ax.set_title(name)

    for ax in axs.flat[len(cmaps):]:
        ax.set_visible(False)

    fig.tight_layout()
    return fig, axs
