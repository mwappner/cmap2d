
from importlib.resources import files
from typing import Literal, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PatchCollection
from matplotlib.patches import Ellipse, Polygon

from ._plot_utils import (
    extent_from_data,
    resolve_cmap2d,
)
from ._typing import CMAP2D
from .colorbar import add_2d_colorbar

DEFAULT_COLORBAR_KWARGS = {
        'xlabel': "U",
        'ylabel': "V",
        "size": 0.15,
}


def show_cmap_in_use(
    cmap: CMAP2D | str,
    *,
    kind: Literal["scatter", "voronoi", "map", "ellipses", "all"] = "scatter",
    ax: Optional[Axes] = None,
    add_colorbar: bool = True,
    colorbar_kwargs: dict | None = None,
    **cmap_kwargs,
):
    """Show a 2D colormap applied to lightweight example data."""
    cmap = resolve_cmap2d(cmap)

    if kind == "all":
        fig, axs = plt.subplots(1, 4, figsize=(12, 3), constrained_layout=True)
        cbar_axes = []
        for ax_i, kind_i in zip(axs, ["scatter", "ellipses", "voronoi", "map"], strict=True):
            _, _, cbar_ax = show_cmap_in_use(cmap, kind=kind_i, # type: ignore
                ax=ax_i, add_colorbar=add_colorbar, colorbar_kwargs=colorbar_kwargs,
                **cmap_kwargs,
            )
            cbar_axes.append(cbar_ax)
        return fig, axs, cbar_axes

    if kind == "scatter":
        return _show_scatter_cmap_in_use(cmap, ax=ax,
            add_colorbar=add_colorbar, colorbar_kwargs=colorbar_kwargs, **cmap_kwargs)

    if kind in {"voronoi"}:
        return _show_voronoi_cmap_in_use(cmap, ax=ax,
            add_colorbar=add_colorbar, colorbar_kwargs=colorbar_kwargs,**cmap_kwargs)

    if kind == "map":
        return _show_countries_cmap_in_use(cmap, ax=ax,
            add_colorbar=add_colorbar, colorbar_kwargs=colorbar_kwargs, **cmap_kwargs)
    
    if kind == "ellipses":
        return _show_ellipses_cmap_in_use(cmap, ax=ax,
            add_colorbar=add_colorbar, colorbar_kwargs=colorbar_kwargs, **cmap_kwargs)

    raise ValueError(f"Unknown kind: {kind!r}")



def _load_example_polygons(filename: str):
    data_path = files("cmap2d.example_data").joinpath(filename)
    with np.load(data_path, allow_pickle=False) as data: # type: ignore (data_path is a valid path)
        polygons = _unpack_polygons(data["vertices"], data["offsets"])
        u = data["u"]
        v = data["v"]
    return polygons, u, v


def _unpack_polygons(vertices: np.ndarray, offsets: np.ndarray) -> list[np.ndarray]:
    return [vertices[offsets[i]:offsets[i + 1]] for i in range(len(offsets) - 1)]


def _show_scatter_cmap_in_use(cmap: CMAP2D, *, ax: Optional[Axes], 
                              add_colorbar: bool, colorbar_kwargs: dict | None, **cmap_kwargs ):
    rng = np.random.default_rng(12)
    x = rng.uniform(0, 1, 180)
    y = rng.uniform(0, 1, 180)

    # u and v with some spacial structyr, with noise added
    u = 6 * x + 0.35 * np.sin(6 * y) + 2 * rng.normal(0, 1, len(x))
    v = -2 + 2 * y + 0.15 * np.cos(8 * x) + rng.normal(0, 1, len(x))


    extent = extent_from_data(u, v, pad_u=0.05, pad_v=0.05)
    colors = cmap(u, v, umin=extent[0], umax=extent[1], vmin=extent[2], vmax=extent[3], **cmap_kwargs)

    if ax is None:
        _, ax = plt.subplots()
    fig = ax.figure
    ax.scatter(x, y, c=colors, s=28, edgecolors="black", linewidths=0.25)
    ax.set_title("Scatter")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    cbar_ax = None
    if add_colorbar:
        colorbar_kwargs = _colorbar_kwargs(colorbar_kwargs)
        cbar_ax = add_2d_colorbar(ax, cmap, **colorbar_kwargs)
    return fig, ax, cbar_ax


def _show_polygon_cmap_in_use( cmap: CMAP2D, filename: str, *, ax: Optional[Axes], 
                              add_colorbar: bool, colorbar_kwargs: dict | None, title: str, **cmap_kwargs):
    polygons, u, v = _load_example_polygons(filename)
    extent = extent_from_data(u, v, pad_u=0.05, pad_v=0.05)
    colors = cmap(u, v, umin=extent[0], umax=extent[1], vmin=extent[2], vmax=extent[3], **cmap_kwargs)

    patches = [Polygon(poly, closed=True) for poly in polygons]
    collection = PatchCollection(patches, facecolors=colors, edgecolors="white", linewidths=0.5)

    if ax is None:
        _, ax = plt.subplots()
    fig = ax.figure
    ax.add_collection(collection)
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])

    cbar_ax = None
    if add_colorbar:
        cbar_ax = add_2d_colorbar(ax, cmap, points=(u, v),
            extent = extent_from_data(u, v, round_digits=1, pad_u="15%", pad_v="15%"),
            **(colorbar_kwargs or {}))
    return fig, ax, cbar_ax

def _show_voronoi_cmap_in_use(cmap: CMAP2D, *, ax: Optional[Axes], 
                              add_colorbar: bool, colorbar_kwargs: dict | None, **cmap_kwargs):
    
    colorbar_kwargs = _colorbar_kwargs(colorbar_kwargs)
    fig, ax, cbar_ax = _show_polygon_cmap_in_use(cmap, "voronoi_polygons.npz", ax=ax,
            add_colorbar=add_colorbar, colorbar_kwargs=colorbar_kwargs, title="Voronoi polygons",
            **cmap_kwargs,
        )
    
    return fig, ax, cbar_ax

def _show_countries_cmap_in_use(cmap: CMAP2D, *, ax: Optional[Axes], 
                              add_colorbar: bool, colorbar_kwargs: dict | None, **cmap_kwargs):
    """
    Data sources:
    - Natural Earth Admin 0 countries, 1:110m, public domain.
    - World Bank Open Data indicators, CC BY 4.0 unless otherwise noted.
    """
    colorbar_kwargs = _colorbar_kwargs(colorbar_kwargs, {'size': 0.25, 'loc': 'lower right',
                                                         'xlabel':"log10 population", 'ylabel':"birth rate / 1,000",})
    fig, ax, cbar_ax = _show_polygon_cmap_in_use(cmap, "country_polygons_lowres.npz", ax=ax,
            add_colorbar=add_colorbar, colorbar_kwargs=colorbar_kwargs, title="SA Map",
            **cmap_kwargs,
        )

    # set colorbar to have a square aspect ratio
    if add_colorbar and cbar_ax is not None: 
        horiz = np.subtract(*cbar_ax.get_xlim())
        vert = np.subtract(*cbar_ax.get_ylim())
        aspect: float = horiz / vert
        cbar_ax.set_aspect(aspect)

    # hide main axis
    ax.set_axis_off()

    return fig, ax, cbar_ax

def _show_ellipses_cmap_in_use(cmap: CMAP2D, *, ax: Optional[Axes],
    add_colorbar: bool, colorbar_kwargs: dict | None, **cmap_kwargs):
    rng = np.random.default_rng(23)

    n = 55
    x = rng.uniform(0.05, 0.95, n)
    y = rng.uniform(0.05, 0.95, n)

    widths = rng.uniform(0.08, 0.22, n)
    heights = rng.uniform(0.03, 0.14, n)
    angles = rng.uniform(0, 180, n)

    # Use semi-structured U/V values so the example has visible spatial/color patterns
    # rather than completely independent random colors: 
    # u is high in the center and fades out radially, v sweeps left to right
    u = 1 - np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
    v = x

    extent = extent_from_data(u, v, pad_u="15%", pad_v="15%")
    lims = {lim:val for lim, val in zip(["umin", "umax", "vmin", "vmax"], extent, strict=True)}
    colors = cmap(u, v, **lims, **cmap_kwargs,)

    patches = [Ellipse(xy=(x_i, y_i), width=w_i, height=h_i, angle=angle_i, )
        for x_i, y_i, w_i, h_i, angle_i in zip(x, y, widths, heights, angles, strict=True)
    ]

    collection = PatchCollection(patches, facecolors=colors, edgecolors="black", linewidths=0.35, alpha=0.8)

    if ax is None:
        _, ax = plt.subplots()

    fig = ax.figure
    ax.add_collection(collection)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Random ellipses")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    cbar_ax = None
    if add_colorbar:
        colorbar_kwargs = _colorbar_kwargs(colorbar_kwargs)
        cbar_ax = add_2d_colorbar(ax, cmap, points=(u, v),
            extent=extent_from_data(u, v, round_digits=1, pad_u="15%", pad_v="15%"),
            **colorbar_kwargs,
        )

    return fig, ax, cbar_ax

def _colorbar_kwargs(colorbar_kwargs: dict | None, override_default_args: dict | None = None) -> dict:
    return {**DEFAULT_COLORBAR_KWARGS, **(override_default_args or {}), **(colorbar_kwargs or {})}