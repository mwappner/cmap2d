from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Optional

import numpy as np
from matplotlib.axes import Axes

from ._plot_utils import coerce_points, points_scatter_kwargs, resolve_extent
from ._typing import CMAP2D

Colorbar2DLoc = Literal[
    "upper left",
    "upper right",
    "lower left",
    "lower right",
    "outside upper left",
    "outside upper right",
    "outside lower left",
    "outside lower right",
    "outside left upper",
    "outside left lower",
    "outside right upper",
    "outside right lower",
]


def add_2d_colorbar(
    ax: Axes,
    cmap2d: CMAP2D,
    *,
    loc: Colorbar2DLoc = "upper right",
    size: float | tuple[float, float] = 0.15,
    pad: float = 0.03,
    extent: tuple[float, float, float, float] | None = None,
    n: int = 128,
    points=None,
    points_kwargs=None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    xticks: Optional[Sequence[float]] = None,
    yticks: Optional[Sequence[float]] = None,
    x_ticklabels: Optional[Sequence[str]] = None,
    y_ticklabels: Optional[Sequence[str]] = None,
    frame: bool = True,
    **cmap_kwargs,
) -> Axes:
    """Add a 2D colormap legend/colorbar to an existing Matplotlib axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Parent axis.
    cmap2d : callable
        A 2D colormap function with signature cmap2d(U, V, **kwargs), returning
        an RGB array with shape U.shape + (3,).
    loc : str
        Placement of the 2D colorbar. Inset locations are:

            "upper left", "upper right", "lower left", "lower right"

        Outside locations are:

            "outside upper left", "outside upper right",
            "outside lower left", "outside lower right",
            "outside left upper", "outside left lower",
            "outside right upper", "outside right lower"

        For outside lower/upper, the final word controls horizontal alignment.
        For outside left/right, the final word controls vertical alignment.
    size : float or tuple of float
        Size as a proportion of the parent axis. If float, the colorbar is square
        with side length `size * min(parent_width, parent_height)` in figure
        coordinates. If tuple, interpreted as `(width_frac, height_frac)`,
        relative to the parent axis width and height respectively.
    pad : float
        Padding as a proportion of the parent axis size. For inset axes, this is
        in parent-axis coordinates. For outside axes, this is converted to figure
        coordinates.
    extent : tuple
        Data extent as `(umin, umax, vmin, vmax)`. Default is `(0, 1, 0, 1)`.
    n : int
        Number of samples along each dimension.
    xlabel, ylabel : str, optional
        Labels for the horizontal and vertical color dimensions.
    xticks, yticks : sequence of float, optional
        Tick locations in colorbar data coordinates.
    x_ticklabels, y_ticklabels : sequence of str, optional
        Custom tick labels.
    frame : bool
        Whether to draw the colorbar axis frame.
    **cmap_kwargs
        Extra keyword arguments passed to `cmap2d`.

    Returns
    -------
    matplotlib.axes.Axes
        The colorbar axis.
    """

    points_arr = coerce_points(points)
    extent, hide_ticks = resolve_extent(extent, points_arr)
    umin, umax, vmin, vmax = extent

    # Sample the 2D color map.
    u = np.linspace(umin, umax, n)
    v = np.linspace(vmin, vmax, n)
    U, V = np.meshgrid(u, v)

    norm_kwargs = dict(cmap_kwargs)
    if norm_kwargs.get("unorm") is None:
        norm_kwargs.setdefault("umin", umin)
        norm_kwargs.setdefault("umax", umax)
    if norm_kwargs.get("vnorm") is None:
        norm_kwargs.setdefault("vmin", vmin)
        norm_kwargs.setdefault("vmax", vmax)

    C = cmap2d(U, V, **norm_kwargs)

    # Create the child axis.
    cax = _make_2d_colorbar_axis(ax, loc=loc, size=size, pad=pad)

    cax.imshow(
        C,
        extent=extent,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
    )

    cax.set_xlim(umin, umax)
    cax.set_ylim(vmin, vmax)

    if xticks is None:
        xticks = [] if hide_ticks else [umin, umax]
    if yticks is None:
        yticks = [] if hide_ticks else [vmin, vmax]

    cax.set_xticks(xticks)
    cax.set_yticks(yticks)

    if points_arr is not None:
        cax.scatter(points_arr[:, 0], points_arr[:, 1], **points_scatter_kwargs(points_kwargs))

    if x_ticklabels is not None:
        cax.set_xticklabels(x_ticklabels)
    if y_ticklabels is not None:
        cax.set_yticklabels(y_ticklabels)

    if xlabel is not None:
        cax.set_xlabel(xlabel)
    if ylabel is not None:
        cax.set_ylabel(ylabel)

    _put_2d_colorbar_ticks_outside(cax, loc)

    cax.set_frame_on(frame)

    return cax


def _make_2d_colorbar_axis(
    ax: Axes,
    *,
    loc: str,
    size: float | tuple[float, float],
    pad: float,
) -> Axes:
    """Create either an inset or outside axis for a 2D colorbar."""

    fig = ax.figure

    outside = loc.startswith("outside ")
    loc_core = loc.removeprefix("outside ").strip()

    if isinstance(size, tuple):
        width_frac, height_frac = size
    else:
        width_frac = height_frac = size

    if not outside:
        # Inset axis, using parent-axis coordinates.
        w = width_frac
        h = height_frac

        vertical, horizontal = loc_core.split()

        if horizontal == "left":
            x0 = pad
        elif horizontal == "right":
            x0 = 1 - pad - w
        else:
            raise ValueError(f"Invalid horizontal location: {horizontal!r}")

        if vertical == "lower":
            y0 = pad
        elif vertical == "upper":
            y0 = 1 - pad - h
        else:
            raise ValueError(f"Invalid vertical location: {vertical!r}")

        return ax.inset_axes((x0, y0, w, h))

    # Outside axis, using figure coordinates.
    bbox = ax.get_position()
    parent_w = bbox.width
    parent_h = bbox.height

    if isinstance(size, tuple):
        cbar_w = width_frac * parent_w
        cbar_h = height_frac * parent_h
    else:
        side = size * min(parent_w, parent_h)
        cbar_w = side
        cbar_h = side

    side, align = loc_core.split()

    if side in {"upper", "lower"}:
        gap = pad * parent_h

        if align == "left":
            x0 = bbox.x0
        elif align == "right":
            x0 = bbox.x1 - cbar_w
        else:
            raise ValueError(f"Invalid alignment for outside {side}: {align!r}")

        if side == "lower":
            y0 = bbox.y0 - gap - cbar_h
        else:
            y0 = bbox.y1 + gap

    elif side in {"left", "right"}:
        gap = pad * parent_w

        if align == "lower":
            y0 = bbox.y0
        elif align == "upper":
            y0 = bbox.y1 - cbar_h
        else:
            raise ValueError(f"Invalid alignment for outside {side}: {align!r}")

        if side == "left":
            x0 = bbox.x0 - gap - cbar_w
        else:
            x0 = bbox.x1 + gap

    else:
        raise ValueError(f"Invalid outside location side: {side!r}")

    return fig.add_axes((x0, y0, cbar_w, cbar_h))

def _put_2d_colorbar_ticks_outside(cax: Axes, loc: str) -> None:
    """Move ticks and labels to the outside-facing sides of a 2D colorbar."""

    loc_core = loc.removeprefix("outside ").strip()
    parts = loc_core.split()

    if len(parts) != 2:
        raise ValueError(f"Invalid loc: {loc!r}")

    first, second = parts

    # For inset locations like "upper right":
    #   x ticks go upper/lower based on vertical position.
    #   y ticks go left/right based on horizontal position.
    if first in {"upper", "lower"} and second in {"left", "right"}:
        x_side = first
        y_side = second

    # For outside side locations like "right upper":
    #   y ticks face the outside side: left/right.
    #   x ticks use the vertical alignment: upper/lower.
    elif first in {"left", "right"} and second in {"upper", "lower"}:
        x_side = second
        y_side = first

    else:
        raise ValueError(f"Invalid loc: {loc!r}")

    if x_side == "upper":
        cax.xaxis.tick_top()
        cax.xaxis.set_label_position("top")
    else:
        cax.xaxis.tick_bottom()
        cax.xaxis.set_label_position("bottom")

    if y_side == "right":
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
    else:
        cax.yaxis.tick_left()
        cax.yaxis.set_label_position("left")

    cax.tick_params(
        axis="both",
        which="both",
        direction="out",
    )
