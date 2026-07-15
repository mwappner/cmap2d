import json
from dataclasses import dataclass
from importlib.resources import as_file, files
from typing import Literal

from ._builtin import CMYCmap2D, RGBCmap2D, RGBCMYCmap2D
from .cmap2d import Cmap2D
from .sampled import make_cmap_from_image

Family = Literal["rgb", "cmy", "rgb_cmy"]
Kind = Literal["analytic", "sampled"]
Origin = Literal["lower", "upper"]


@dataclass(frozen=True)
class CmapInfo:
    name: str
    category: str
    kind: Kind
    display_name: str
    description: str = ""
    source: str | None = None
    source_url: str | None = None
    license: str | None = None
    reference: list[str] | None = None
    image: str | None = None
    origin: Origin | None = None
    upstream_class: str | None = None


@dataclass(frozen=True)
class Cmap2DSpec:
    name: str
    category: str
    kind: Kind
    display_name: str
    description: str = ""
    family: Family | None = None
    channels: str | None = None
    source: str | None = None
    source_url: str | None = None
    license: str | None = None
    reference: list[str] | None = None
    image: str | None = None
    origin: Origin | None = None
    upstream_class: str | None = None

    def info(self) -> CmapInfo:
        return CmapInfo(
            name=self.name,
            category=self.category,
            kind=self.kind,
            display_name=self.display_name,
            description=self.description,
            source=self.source,
            source_url=self.source_url,
            license=self.license,
            reference=self.reference,
            image=self.image,
            origin=self.origin,
            upstream_class=self.upstream_class,
        )


ANALYTIC_CMAP_SPECS: dict[str, Cmap2DSpec] = {
    "RG": Cmap2DSpec("RG", "RGB", "analytic", "RG", "Map U to red and V to green.", "rgb", "RG"),
    "RB": Cmap2DSpec("RB", "RGB", "analytic", "RB", "Map U to red and V to blue.", "rgb", "RB"),
    "GB": Cmap2DSpec("GB", "RGB", "analytic", "GB", "Map U to green and V to blue.", "rgb", "GB"),
    "CM": Cmap2DSpec("CM", "CMY", "analytic", "CM", "Map U to cyan and V to magenta.", "cmy", "CM"),
    "MY": Cmap2DSpec("MY", "CMY", "analytic", "MY", "Map U to magenta and V to yellow.", "cmy", "MY"),
    "CY": Cmap2DSpec("CY", "CMY", "analytic", "CY", "Map U to cyan and V to yellow.", "cmy", "CY"),
    "RC": Cmap2DSpec("RC", "RGB-CMY", "analytic", "RC", "Map U to red and V to cyan.", "rgb_cmy", "RC"),
    "RM": Cmap2DSpec("RM", "RGB-CMY", "analytic", "RM", "Map U to red and V to magenta.", "rgb_cmy", "RM"),
    "RY": Cmap2DSpec("RY", "RGB-CMY", "analytic", "RY", "Map U to red and V to yellow.", "rgb_cmy", "RY"),
    "GC": Cmap2DSpec("GC", "RGB-CMY", "analytic", "GC", "Map U to green and V to cyan.", "rgb_cmy", "GC"),
    "GM": Cmap2DSpec("GM", "RGB-CMY", "analytic", "GM", "Map U to green and V to magenta.", "rgb_cmy", "GM"),
    "GY": Cmap2DSpec("GY", "RGB-CMY", "analytic", "GY", "Map U to green and V to yellow.", "rgb_cmy", "GY"),
    "BC": Cmap2DSpec("BC", "RGB-CMY", "analytic", "BC", "Map U to blue and V to cyan.", "rgb_cmy", "BC"),
    "BM": Cmap2DSpec("BM", "RGB-CMY", "analytic", "BM", "Map U to blue and V to magenta.", "rgb_cmy", "BM"),
    "BY": Cmap2DSpec("BY", "RGB-CMY", "analytic", "BY", "Map U to blue and V to yellow.", "rgb_cmy", "BY"),
}


def _load_external_cmap_specs() -> dict[str, Cmap2DSpec]:
    data = json.loads(
        files("cmap2d.external_data.colormap_explorer")
        .joinpath("metadata.json")
        .read_text(encoding="utf-8")
    )
    specs = {}
    for entry in data["colormaps"]:
        name = entry["name"]
        specs[name] = Cmap2DSpec(
            name=name,
            category=entry.get("category", "ColorMap Explorer"),
            kind="sampled",
            display_name=entry.get("display_name", name),
            description=entry.get("description", ""),
            source=entry.get("source", data["source"]["name"]),
            source_url=entry.get("source_url", data["source"]["url"]),
            license=entry.get("license", data["source"]["license"]),
            reference=entry.get("reference") or [],
            image=entry["image"],
            origin=entry.get("origin", "upper"),
            upstream_class=entry.get("upstream_class"),
        )
    return specs


EXTERNAL_CMAP_SPECS = _load_external_cmap_specs()
CMAP_SPECS: dict[str, Cmap2DSpec] = {**ANALYTIC_CMAP_SPECS, **EXTERNAL_CMAP_SPECS}
CMAPS = CMAP_SPECS


def _build_cmap_from_spec(spec: Cmap2DSpec) -> Cmap2D:
    if spec.kind == "sampled":
        return _build_sampled_cmap(spec)

    if spec.family == "rgb":
        return RGBCmap2D(channels=spec.channels or "RG", name=spec.name, description=spec.description)
    if spec.family == "cmy":
        return CMYCmap2D(channels=spec.channels or "CM", name=spec.name, description=spec.description)
    if spec.family == "rgb_cmy":
        return RGBCMYCmap2D(channels=spec.channels or "RC", name=spec.name, description=spec.description)

    raise ValueError(f"Unknown cmap family: {spec.family!r}")


def _build_sampled_cmap(spec: Cmap2DSpec) -> Cmap2D:
    image_path = files("cmap2d.external_data.colormap_explorer").joinpath(spec.image or "")
    with as_file(image_path) as path:
        return make_cmap_from_image(
            path,
            origin=spec.origin or "upper",
            name=spec.name,
            description=spec.description,
        )


def list_canonical_2d_cmaps() -> tuple[str, ...]:
    """List the canonical named 2D colormaps."""
    return tuple(sorted(CMAP_SPECS))


def list_2d_cmaps(
    *,
    category: str | None = None,
    source: str | None = None,
    kind: str | None = None,
) -> tuple[str, ...]:
    """List available named 2D colormaps, optionally filtered by metadata."""
    names = {
        name for name, spec in CMAP_SPECS.items()
        if _matches_filters(spec, category=category, source=source, kind=kind)
    }
    for name, spec in ANALYTIC_CMAP_SPECS.items():
        if _matches_filters(spec, category=category, source=source, kind=kind):
            names.add(name[::-1])
    return tuple(sorted(names))


def list_2d_cmap_categories() -> tuple[str, ...]:
    """List available 2D colormap categories."""
    preferred = ("RGB", "CMY", "RGB-CMY", "ColorMap Explorer")
    categories = {spec.category for spec in CMAP_SPECS.values()}
    return tuple(category for category in preferred if category in categories) + tuple(
        sorted(categories - set(preferred))
    )


def list_2d_cmap_sources() -> tuple[str, ...]:
    """List non-empty 2D colormap sources."""
    return tuple(sorted({spec.source for spec in CMAP_SPECS.values() if spec.source}))


def cmap_info(name: str | Cmap2D) -> CmapInfo:
    """Return metadata for a named 2D colormap or named colormap object."""
    name = _coerce_cmap_name(name)
    spec = _resolve_spec(name)
    if spec.name == _normalize_external_name(name) or spec.name == name.upper():
        return spec.info()

    alias_name = name.upper()
    info = spec.info()
    return CmapInfo(
        name=alias_name,
        category=info.category,
        kind=info.kind,
        display_name=alias_name,
        description=f"Alias of {spec.name!r} with U and V axes swapped.",
        source=info.source,
        source_url=info.source_url,
        license=info.license,
        reference=info.reference,
        image=info.image,
        origin=info.origin,
        upstream_class=info.upstream_class,
    )


def describe_2d_cmap(name: str | Cmap2D) -> str:
    """Return a short description for a named 2D colormap."""
    return cmap_info(name).description


def get_2d_cmap(name: str) -> Cmap2D:
    """Get a 2D colormap by name."""
    spec = _resolve_spec(name)
    requested_name = name.upper()

    if requested_name != spec.name and requested_name == spec.name[::-1]:
        cmap = _build_cmap_from_spec(spec)
        return cmap.swapped().with_name(requested_name)

    return _build_cmap_from_spec(spec)


def _resolve_spec(name: str) -> Cmap2DSpec:
    requested_name = name.upper()
    if requested_name in ANALYTIC_CMAP_SPECS:
        return ANALYTIC_CMAP_SPECS[requested_name]

    reversed_name = requested_name[::-1]
    if reversed_name in ANALYTIC_CMAP_SPECS:
        return ANALYTIC_CMAP_SPECS[reversed_name]

    external_name = _normalize_external_name(name)
    if external_name in EXTERNAL_CMAP_SPECS:
        return EXTERNAL_CMAP_SPECS[external_name]

    raise ValueError(
        f"Unknown 2D colormap {name!r}. "
        f"Available colormaps are: {', '.join(list_2d_cmaps())}."
    )


def _coerce_cmap_name(name: str | Cmap2D) -> str:
    if isinstance(name, Cmap2D):
        if name.name is None:
            raise ValueError("Cannot look up metadata for an unnamed colormap object.")
        return name.name
    return name


def _normalize_external_name(name: str) -> str:
    return name.lower().replace("-", "_")


def _matches_filters(
    spec: Cmap2DSpec,
    *,
    category: str | None,
    source: str | None,
    kind: str | None,
) -> bool:
    if category is not None and spec.category.lower() != category.lower():
        return False
    if source is not None and (spec.source or "").lower() != source.lower():
        return False
    if kind is not None and spec.kind != kind.lower():
        return False
    return True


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
