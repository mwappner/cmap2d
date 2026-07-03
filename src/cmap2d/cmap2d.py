from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Optional

import numpy as np
from matplotlib.colors import Normalize
from numpy.typing import ArrayLike, NDArray

from ._color_utils import adjust_colors_saturation, blend_colors_with_background
from ._normalize import apply_normalization


@dataclass(frozen=True, kw_only=True)
class Cmap2D(ABC):
    """Base class for callable 2D colormaps.

A ``Cmap2D`` maps two scalar coordinates, ``U`` and ``V``, to RGB or RGBA
colors. Instances are callable:

    colors = cmap(U, V)

``U`` and ``V`` may be scalars or array-like objects. They are normalized
independently to the unit interval before being mapped to colors. Inputs are
broadcast against each other, and the returned color array has shape
``broadcast(U, V).shape + (3,)`` for RGB maps or
``broadcast(U, V).shape + (4,)`` for RGBA maps.

Normalization can be controlled either by storing defaults on the colormap
object or by passing call-time arguments. Call-time arguments take precedence
over stored defaults.

Parameters
----------
name : str, optional
    Human-readable colormap name.
description : str, optional
    Short user-facing description of the colormap.
umin, umax : float, optional
    Stored default extent for the U coordinate. If no normalizer is provided,
    U is linearly normalized using this extent.
vmin, vmax : float, optional
    Stored default extent for the V coordinate. If no normalizer is provided,
    V is linearly normalized using this extent.
unorm, vnorm : matplotlib.colors.Normalize, optional
    Stored default normalizers for U and V. If provided, they take the place of
    extent-based normalization for the corresponding coordinate.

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
    RGB or RGBA colors with shape ``broadcast(U, V).shape + (3,)`` or
    ``broadcast(U, V).shape + (4,)``.

Notes
-----
Colormap objects are immutable. Methods such as ``with_extents()``,
``with_norms()``, ``swapped()``, ``reversed_u()``, ``reversed_v()``,
``lightened()``, ``darkened()``, and ``desaturated()`` return new colormap
objects and leave the original unchanged.

Subclasses implement ``_map_normalized(U_norm, V_norm)``, which receives
already-normalized coordinates in the unit interval and returns RGB or RGBA
colors.
"""

    name: Optional[str] = None
    description: Optional[str] = None

    umin: Optional[float] = None
    umax: Optional[float] = None
    vmin: Optional[float] = None
    vmax: Optional[float] = None

    unorm: Optional[Normalize] = None
    vnorm: Optional[Normalize] = None

    def __call__(self, U: ArrayLike, V: ArrayLike, *,
        unorm: Optional[Normalize] = None, vnorm: Optional[Normalize] = None,
        umin: Optional[float] = None, umax: Optional[float] = None,
        vmin: Optional[float] = None, vmax: Optional[float] = None,
    ) -> NDArray:
        """Map U and V values to RGB or RGBA colors.

        Call-time normalization arguments override the defaults stored on the
        colormap object.
        """
        u_extent_override = umin is not None or umax is not None
        v_extent_override = vmin is not None or vmax is not None
        u_norm_override = unorm is not None
        v_norm_override = vnorm is not None

        if u_norm_override:
            effective_unorm = unorm
            effective_umin = umin
            effective_umax = umax
        elif u_extent_override:
            effective_unorm = None
            effective_umin = self.umin if umin is None else umin
            effective_umax = self.umax if umax is None else umax
        else:
            effective_unorm = self.unorm
            effective_umin = self.umin
            effective_umax = self.umax

        if v_norm_override:
            effective_vnorm = vnorm
            effective_vmin = vmin
            effective_vmax = vmax
        elif v_extent_override:
            effective_vnorm = None
            effective_vmin = self.vmin if vmin is None else vmin
            effective_vmax = self.vmax if vmax is None else vmax
        else:
            effective_vnorm = self.vnorm
            effective_vmin = self.vmin
            effective_vmax = self.vmax

        U_norm, V_norm = apply_normalization(U, V,
            unorm=effective_unorm,
            vnorm=effective_vnorm,
            umin=effective_umin,
            umax=effective_umax,
            vmin=effective_vmin,
            vmax=effective_vmax,
        )

        U_norm = np.asarray(U_norm)
        V_norm = np.asarray(V_norm)
        U_norm, V_norm = np.broadcast_arrays(U_norm, V_norm)

        return self._map_normalized(U_norm, V_norm)

    @abstractmethod
    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        """Map normalized U and V coordinates to RGB or RGBA colors."""

    def with_extents(self, *,
        umin: Optional[float] = None, umax: Optional[float] = None,
        vmin: Optional[float] = None, vmax: Optional[float] = None,
    ) -> Cmap2D:
        return replace(self,
            umin=self.umin if umin is None else umin,
            umax=self.umax if umax is None else umax,
            vmin=self.vmin if vmin is None else vmin,
            vmax=self.vmax if vmax is None else vmax,
            unorm=None if umin is not None or umax is not None else self.unorm,
            vnorm=None if vmin is not None or vmax is not None else self.vnorm,
        )

    def with_norms(self, *,
        unorm: Optional[Normalize] = None, vnorm: Optional[Normalize] = None,
    ) -> Cmap2D:
        return replace(self,
            unorm=self.unorm if unorm is None else unorm,
            vnorm=self.vnorm if vnorm is None else vnorm,
            umin=None if unorm is not None else self.umin,
            umax=None if unorm is not None else self.umax,
            vmin=None if vnorm is not None else self.vmin,
            vmax=None if vnorm is not None else self.vmax,
        )

    def with_name(self, name: Optional[str]) -> Cmap2D:
        """Return a new colormap with the given name."""
        return replace(self, name=name)

    def swapped(self) -> Cmap2D:
        """Return a new colormap with U and V axes swapped."""
        return SwappedCmap2D(base=self, **self._normalization_defaults())

    def reversed_u(self) -> Cmap2D:
        """Return a new colormap with the U axis reversed."""
        return ReversedUCmap2D(base=self, **self._normalization_defaults())

    def reversed_v(self) -> Cmap2D:
        """Return a new colormap with the V axis reversed."""
        return ReversedVCmap2D(base=self, **self._normalization_defaults())

    def with_alpha(self, alpha: float = 1.0, background: Any = "white") -> Cmap2D:
        """Return a new colormap that blends with a background color. The resulting
        colors do not gain the corresponding alpha channel. Instead, they are modified
        as if they were blended with the background color using the given alpha value.
        This is useful for creating a "whitened" or "darkened" version of a colormap
        for use on light or dark backgrounds.
        """
        _validate_fraction("alpha", alpha)
        return AlphaBlendedCmap2D(
            base=self,
            alpha=alpha,
            background=background,
            **self._transformation_defaults(f"with_alpha({alpha:g})"),
        )

    def lightened(self, amount: float = 0.5) -> Cmap2D:
        """Return a new colormap that is lightened by blending with a white background."""
        _validate_fraction("amount", amount)
        return AlphaBlendedCmap2D(
            base=self,
            alpha=1 - amount,
            background="white",
            **self._transformation_defaults(f"lightened({amount:g})"),
        )

    def darkened(self, amount: float = 0.5) -> Cmap2D:
        """Return a new colormap that is darkened by blending with a black background."""
        _validate_fraction("amount", amount)
        return AlphaBlendedCmap2D(
            base=self,
            alpha=1 - amount,
            background="black",
            **self._transformation_defaults(f"darkened({amount:g})"),
        )

    def with_saturation(self, amount: float = 1.0) -> Cmap2D:
        """
        Return a new colormap that is adjusted in saturation by the given amount.
        A value of 1.0 leaves saturation unchanged, values less than 1.0 desaturate
        the colors, and values greater than 1.0 increase saturation.
        """
        _validate_non_negative("amount", amount)
        return SaturationAdjustedCmap2D(
            base=self,
            amount=amount,
            **self._transformation_defaults(f"with_saturation({amount:g})"),
        )

    def desaturated(self, amount: float = 0.5) -> Cmap2D:
        """
        Return a new colormap that is desaturated by the given amount. A value
        of 0.0 leaves saturation unchanged, and a value of 1.0 fully desaturates
        the colors to grayscale.
        """
        _validate_fraction("amount", amount)
        return SaturationAdjustedCmap2D(
            base=self,
            amount=1 - amount,
            **self._transformation_defaults(f"desaturated({amount:g})"),
        )

    def saturated(self, amount: float = 1.5) -> Cmap2D:
        """
        Return a new colormap that is saturated by the given amount. A value
        of 1.0 leaves saturation unchanged, and values greater than 1.0
        increase saturation.
        """
        _validate_non_negative("amount", amount)
        return SaturationAdjustedCmap2D(
            base=self,
            amount=amount,
            **self._transformation_defaults(f"saturated({amount:g})"),
        )

    def _normalization_defaults(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "umin": self.umin,
            "umax": self.umax,
            "vmin": self.vmin,
            "vmax": self.vmax,
            "unorm": self.unorm,
            "vnorm": self.vnorm,
        }

    def _transformation_defaults(self, transform_name: str) -> dict:
        defaults = self._normalization_defaults()
        defaults["name"] = f"{self.__name__}.{transform_name}"
        return defaults

    @property
    def __name__(self) -> str: # type: ignore (override)
        return self.name or self.__class__.__name__


@dataclass(frozen=True, kw_only=True)
class SwappedCmap2D(Cmap2D):
    """A wrapper that swaps normalized U and V before mapping colors."""

    base: Cmap2D

    def __post_init__(self) -> None:
        object.__setattr__(self, "__doc__", self.base.__doc__)

    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        return self.base._map_normalized(V_norm, U_norm)


@dataclass(frozen=True, kw_only=True)
class ReversedUCmap2D(Cmap2D):
    """A wrapper that reverses normalized U before mapping colors."""

    base: Cmap2D

    def __post_init__(self) -> None:
        object.__setattr__(self, "__doc__", self.base.__doc__)

    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        return self.base._map_normalized(1 - U_norm, V_norm)


@dataclass(frozen=True, kw_only=True)
class ReversedVCmap2D(Cmap2D):
    """A wrapper that reverses normalized V before mapping colors."""

    base: Cmap2D

    def __post_init__(self) -> None:
        object.__setattr__(self, "__doc__", self.base.__doc__)


    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        return self.base._map_normalized(U_norm, 1 - V_norm)


@dataclass(frozen=True, kw_only=True)
class AlphaBlendedCmap2D(Cmap2D):
    """A wrapper that blends a colormap with a background color."""

    base: Cmap2D
    alpha: float = 1.0
    background: Any = "white"

    def __post_init__(self) -> None:
        _validate_fraction("alpha", self.alpha)
        object.__setattr__(self, "__doc__", self.base.__doc__)

    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        colors = self.base._map_normalized(U_norm, V_norm)
        return blend_colors_with_background(
            colors,
            alpha=self.alpha,
            background=self.background,
        )


@dataclass(frozen=True, kw_only=True)
class SaturationAdjustedCmap2D(Cmap2D):
    """A wrapper that multiplies RGB saturation in HLS space."""

    base: Cmap2D
    amount: float = 1.0

    def __post_init__(self) -> None:
        _validate_non_negative("amount", self.amount)
        object.__setattr__(self, "__doc__", self.base.__doc__)

    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        colors = self.base._map_normalized(U_norm, V_norm)
        return adjust_colors_saturation(colors, self.amount)


def _validate_fraction(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1.")


def _validate_non_negative(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    