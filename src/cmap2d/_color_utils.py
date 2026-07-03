import colorsys
import re
from typing import Any

import numpy as np
from matplotlib.colors import to_rgb
from numpy.typing import NDArray


def hex_to_rgb(hex_color: str) -> NDArray:
    """Convert a hex color string to an RGB array with values in the range [0, 1]."""
    hex_color = hex_color.lstrip("#")
    return np.array([int(hex_color[i:i + 2], 16) / 255 for i in (0, 2, 4)])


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
    if isinstance(color, str) and re.fullmatch(r"[0-9a-fA-F]{6}", color):
        color = f"#{color}"
    return np.asarray(to_rgb(color), dtype=float)


def split_rgb_alpha(colors: NDArray) -> tuple[NDArray, NDArray | None]:
    """Split an RGB or RGBA color array into RGB channels and optional alpha."""
    colors = np.asarray(colors, dtype=float)
    if colors.shape[-1] == 3:
        return colors[..., :3], None
    if colors.shape[-1] == 4:
        return colors[..., :3], colors[..., 3:]
    raise ValueError("colors must have a final dimension of 3 or 4.")


def join_rgb_alpha(rgb: NDArray, alpha: NDArray | None) -> NDArray:
    """Join RGB channels and an optional alpha channel."""
    if alpha is None:
        return rgb
    return np.concatenate([rgb, alpha], axis=-1)


def blend_colors_with_background(
    colors: NDArray,
    *,
    alpha: float,
    background: Any = "white",
) -> NDArray:
    """Blend RGB channels with a background color and preserve existing alpha."""
    rgb, existing_alpha = split_rgb_alpha(colors)
    background_rgb = color_to_rgb_array(background)
    blended = alpha * rgb + (1 - alpha) * background_rgb
    return join_rgb_alpha(np.clip(blended, 0, 1), existing_alpha)


def adjust_colors_saturation(colors: NDArray, amount: float) -> NDArray:
    """Multiply RGB saturation in HLS space and preserve existing alpha."""
    rgb, alpha = split_rgb_alpha(colors)
    flat_rgb = rgb.reshape(-1, 3)
    adjusted = np.empty_like(flat_rgb)

    for i, (r, g, b) in enumerate(flat_rgb):
        h, lightness, saturation = colorsys.rgb_to_hls(r, g, b)
        saturation = np.clip(amount * saturation, 0, 1)
        adjusted[i] = colorsys.hls_to_rgb(h, lightness, saturation)

    adjusted = adjusted.reshape(rgb.shape)
    return join_rgb_alpha(np.clip(adjusted, 0, 1), alpha)
