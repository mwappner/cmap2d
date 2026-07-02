from ._builtin import CMYCmap2D, RGBCmap2D, RGBCMYCmap2D
from .cmap2d import Cmap2D
from .colorbar import add_2d_colorbar
from .constructors import TwoColorsCmap2D, make_two_colors_cmap
from .registry import (
    cm,
    describe_2d_cmap,
    get_2d_cmap,
    list_2d_cmaps,
    list_canonical_2d_cmaps,
)
from .visualization import show_2d_cmap, show_2d_cmaps
from ._demo import show_cmap_in_use
from ._plot_utils import extent_from_data

__all__ = [
    'Cmap2D',
    'RGBCmap2D',
    'CMYCmap2D',
    'RGBCMYCmap2D',
    'TwoColorsCmap2D',
    'cm',
    'get_2d_cmap',
    'list_2d_cmaps',
    'list_canonical_2d_cmaps',
    'describe_2d_cmap',
    'show_2d_cmap',
    'show_2d_cmaps',
    'show_cmap_in_use',
    'extent_from_data',
    'add_2d_colorbar',
    'make_two_colors_cmap',
]
