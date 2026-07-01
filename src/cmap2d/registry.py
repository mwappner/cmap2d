from dataclasses import dataclass
from typing import Literal

from ._builtin import CMYCmap2D, RGBCmap2D, RGBCMYCmap2D
from .cmap2d import Cmap2D

Family = Literal["rgb", "cmy", "rgb_cmy"]


@dataclass(frozen=True)
class Cmap2DSpec:
    family: Family
    channels: str
    description: str = ""


CMAP_SPECS: dict[str, Cmap2DSpec] = {
        "RG": Cmap2DSpec("rgb", "RG", "Map U to red and V to green."),
        "RB": Cmap2DSpec("rgb", "RB", "Map U to red and V to blue."),
        "GB": Cmap2DSpec("rgb", "GB", "Map U to green and V to blue."),
        "CM": Cmap2DSpec("cmy", "CM", "Map U to cyan and V to magenta."),
        "MY": Cmap2DSpec("cmy", "MY", "Map U to magenta and V to yellow."),
        "CY": Cmap2DSpec("cmy", "CY", "Map U to cyan and V to yellow."),
        "RC": Cmap2DSpec("rgb_cmy", "RC", "Map U to red and V to cyan."),
        "RM": Cmap2DSpec("rgb_cmy", "RM", "Map U to red and V to magenta."),
        "RY": Cmap2DSpec("rgb_cmy", "RY", "Map U to red and V to yellow."),
        "GC": Cmap2DSpec("rgb_cmy", "GC", "Map U to green and V to cyan."),
        "GM": Cmap2DSpec("rgb_cmy", "GM", "Map U to green and V to magenta."),
        "GY": Cmap2DSpec("rgb_cmy", "GY", "Map U to green and V to yellow."),
        "BC": Cmap2DSpec("rgb_cmy", "BC", "Map U to blue and V to cyan."),
        "BM": Cmap2DSpec("rgb_cmy", "BM", "Map U to blue and V to magenta."),
        "BY": Cmap2DSpec("rgb_cmy", "BY", "Map U to blue and V to yellow."),
    }

CMAPS = CMAP_SPECS


def _build_cmap_from_spec(name: str, spec: Cmap2DSpec) -> Cmap2D:
    if spec.family == "rgb":
        return RGBCmap2D(channels=spec.channels, name=name, description=spec.description)
    if spec.family == "cmy":
        return CMYCmap2D(channels=spec.channels, name=name, description=spec.description)
    if spec.family == "rgb_cmy":
        return RGBCMYCmap2D(channels=spec.channels, name=name, description=spec.description)

    raise ValueError(f"Unknown cmap family: {spec.family!r}")


def list_canonical_2d_cmaps() -> tuple[str, ...]:
    """List the canonical named 2D colormaps."""
    return tuple(sorted(CMAP_SPECS))


def list_2d_cmaps() -> tuple[str, ...]:
    """List the available named 2D colormaps, including reversed-name aliases."""
    names = set(CMAP_SPECS)
    names.update(name[::-1] for name in CMAP_SPECS)
    return tuple(sorted(names))


def describe_2d_cmap(name: str) -> str:
    """Return a short description for a named 2D colormap."""
    requested_name = name.upper()

    if requested_name in CMAP_SPECS:
        return CMAP_SPECS[requested_name].description

    reversed_name = requested_name[::-1]
    if reversed_name in CMAP_SPECS:
        return f"Alias of {reversed_name!r} with U and V axes swapped."

    raise ValueError(
        f"Unknown 2D colormap {requested_name!r}. "
        f"Available colormaps are: {', '.join(list_2d_cmaps())}."
    )


def get_2d_cmap(name: str) -> Cmap2D:
    """ Get a 2D colormap by name. The available colormaps are: 'RG', 'RB', 'GB', 'CM', 'MY',
    'CY', 'RC', 'RM', 'RY', 'GC', 'GM', 'GY', 'BC', 'BM' and 'BY'.
    
    Parameters
    ----------
    name : str
        The name of the colormap to get. Must be two characters long out of R, G, B, C, M and
        Y. For exaple 'RB' or 'GC'.

    Returns
    -------
    Cmap2D
        The requested colormap as a callable object that takes U and V as input and returns
        an array of RGB colors.
    """

    requested_name = name.upper()

    if len(requested_name) != 2 or not all(c in 'RGBCMY' for c in requested_name):
        raise ValueError("Colormap name must be two characters long, with each character one of R, G, B, C, M or Y.")

    if requested_name in CMAP_SPECS:
        return _build_cmap_from_spec(requested_name, CMAP_SPECS[requested_name])

    reversed_name = requested_name[::-1] # try reversing the name, e.g. 'RG' -> 'GR'
    if reversed_name in CMAP_SPECS:
        cmap = _build_cmap_from_spec(reversed_name, CMAP_SPECS[reversed_name])
        return cmap.swapped().with_name(requested_name)

    raise ValueError(
        f"Unknown 2D colormap {requested_name!r}. "
        f"Available colormaps are: {', '.join(list_2d_cmaps())}."
    )


class CmapNamespace:
    """Lazy namespace for built-in 2D colormaps."""

    def __getattr__(self, name: str) -> Cmap2D:
        try:
            return get_2d_cmap(name)
        except ValueError as exc:
            raise AttributeError(name) from exc

    def __dir__(self) -> list[str]:
        return list(list_2d_cmaps())


cm = CmapNamespace()
