from ._builtin import CMYCmap2D, RGBCmap2D, RGBCMYCmap2D
from ._demo import show_cmap_in_use
from ._plot_utils import extent_from_data
from .cmap2d import Cmap2D
from .colorbar import add_2d_colorbar
from .constructors import (
    FourCornersCmap2D,
    TwoColorsCmap2D,
    make_four_corners_cmap,
    make_two_colors_cmap,
)
from .registry import (
    cm,
    cmap_info,
    describe_2d_cmap,
    get_2d_cmap,
    list_2d_cmap_categories,
    list_2d_cmap_sources,
    list_2d_cmaps,
    list_canonical_2d_cmaps,
)
from .sampled import (
    SampledCmap2D,
    make_cmap_from_image,
    make_sampled_cmap,
    sample_cmap,
    save_cmap_image,
)
from .visualization import show_2d_cmap, show_2d_cmaps

__all__ = [
    'Cmap2D',
    'RGBCmap2D',
    'CMYCmap2D',
    'RGBCMYCmap2D',
    'TwoColorsCmap2D',
    'FourCornersCmap2D',
    'SampledCmap2D',
    'cm',
    'get_2d_cmap',
    'list_2d_cmaps',
    'list_canonical_2d_cmaps',
    'list_2d_cmap_categories',
    'list_2d_cmap_sources',
    'cmap_info',
    'describe_2d_cmap',
    'show_2d_cmap',
    'show_2d_cmaps',
    'show_cmap_in_use',
    'extent_from_data',
    'add_2d_colorbar',
    'make_two_colors_cmap',
    'make_four_corners_cmap',
    'make_sampled_cmap',
    'make_cmap_from_image',
    'sample_cmap',
    'save_cmap_image',
]
