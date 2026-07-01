import math
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from .base import CMAP2D
from .cmap2d import Cmap2D
from .cmy import CMYCmap2D
from .rgb import RGBCmap2D
from .rgb_cmy import RGBCMYCmap2D

RG_2Dcmap = RGBCmap2D(channels='RG', name='RG')
""" A 2D colormap that maps U to red and V to green. The blue channel is set to zero. See RGBCmap2D for details.
"""

RB_2Dcmap = RGBCmap2D(channels='RB', name='RB')
""" A 2D colormap that maps U to red and V to blue. The green channel is set to zero. See RGBCmap2D for details.
"""

GB_2Dcmap = RGBCmap2D(channels='GB', name='GB')
""" A 2D colormap that maps U to green and V to blue. The red channel is set to zero. See RGBCmap2D for details.
"""

CM_2Dcmap = CMYCmap2D(channels='CM', name='CM')
""" A 2D colormap that maps U to cyan and V to magenta. See CMYCmap2D for details.
"""

MY_2Dcmap = CMYCmap2D(channels='MY', name='MY')
""" A 2D colormap that maps U to magenta and V to yellow. See CMYCmap2D for details.
"""

CY_2Dcmap = CMYCmap2D(channels='CY', name='CY')
""" A 2D colormap that maps U to cyan and V to yellow. See CMYCmap2D for details.
"""

RC_2Dcmap = RGBCMYCmap2D(channels='RC', name='RC')
""" A 2D colormap that maps U to red and V to cyan. See RGBCMYCmap2D for details.
"""

GM_2Dcmap = RGBCMYCmap2D(channels='GM', name='GM')
""" A 2D colormap that maps U to green and V to magenta. See RGBCMYCmap2D for details.
"""

BY_2Dcmap = RGBCMYCmap2D(channels='BY', name='BY')
""" A 2D colormap that maps U to blue and V to yellow. See RGBCMYCmap2D for details.
"""

RM_2Dcmap = RGBCMYCmap2D(channels='RM', name='RM')
""" A 2D colormap that maps U to red and V to magenta. See RGBCMYCmap2D for details.
"""

RY_2Dcmap = RGBCMYCmap2D(channels='RY', name='RY')
""" A 2D colormap that maps U to red and V to yellow. See RGBCMYCmap2D for details.
"""

GC_2Dcmap = RGBCMYCmap2D(channels='GC', name='GC')
""" A 2D colormap that maps U to green and V to cyan. See RGBCMYCmap2D for details.
"""

GY_2Dcmap = RGBCMYCmap2D(channels='GY', name='GY')
""" A 2D colormap that maps U to green and V to yellow. See RGBCMYCmap2D for details.
"""

BC_2Dcmap = RGBCMYCmap2D(channels='BC', name='BC')
""" A 2D colormap that maps U to blue and V to cyan. See RGBCMYCmap2D for details.
"""

BM_2Dcmap = RGBCMYCmap2D(channels='BM', name='BM')
""" A 2D colormap that maps U to blue and V to magenta. See RGBCMYCmap2D for details.
"""


CMAPS = {
        "RG": RG_2Dcmap,
        "RB": RB_2Dcmap,
        "GB": GB_2Dcmap,
        "CM": CM_2Dcmap,
        "MY": MY_2Dcmap,
        "CY": CY_2Dcmap,
        "RC": RC_2Dcmap,
        "RM": RM_2Dcmap,
        "RY": RY_2Dcmap,
        "GC": GC_2Dcmap,
        "GM": GM_2Dcmap,
        "GY": GY_2Dcmap,
        "BC": BC_2Dcmap,
        "BM": BM_2Dcmap,
        "BY": BY_2Dcmap
    }


def list_2d_cmaps() -> tuple[str, ...]:
    """List the available named 2D colormaps."""
    return tuple(CMAPS)


def get_2d_cmap(name: str) -> Cmap2D:
    """ Get a 2D colormap by name. The available colormaps are: 'RG', 'RB', 'GB', 'CM', 'MY', 'CY', 'RC', 'RM', 'RY', 'GC', 'GM', 'GY', 'BC', 'BM' and 'BY'.
    
    Parameters
    ----------
    name : str
        The name of the colormap to get. Must be two characters long out of R, G, B, C, M and Y. For exaple 'RB' or 'GC'.

    Returns
    -------
    Cmap2D
        The requested colormap as a callable object that takes U and V as input and returns an array of RGB colors.
    """

    requested_name = name.upper()

    if len(requested_name) != 2 or not all(c in 'RGBCMY' for c in requested_name):
        raise ValueError("Colormap name must be two characters long, with each character one of R, G, B, C, M or Y.")

    lookup_name = requested_name
    if lookup_name not in CMAPS:
        lookup_name = lookup_name[::-1] # try reversing the name, e.g. 'RG' -> 'GR'
        if lookup_name not in CMAPS:
            raise ValueError(f"Colormap '{requested_name}' not found. Available colormaps are: {list_2d_cmaps()}.")

    return CMAPS[lookup_name]


def show_2d_cmap(
    cmap: CMAP2D,
    ax: Optional[Axes] = None,
    *,
    n: int = 128,
    extent: tuple[float, float, float, float] = (0, 1, 0, 1),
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
    ax.imshow(c, extent=extent, origin=origin)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title if title is not None else getattr(cmap, "__name__", cmap.__class__.__name__))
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
