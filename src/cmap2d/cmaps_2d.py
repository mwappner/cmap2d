import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

# typing imports
from typing import Callable, Optional
from numpy.typing import ArrayLike, NDArray
from matplotlib.axes import Axes

from .rgb import _RGB_base_2Dcmap
from .cmy import _CMY_base_2Dcmap
from .rgb_cmy import _RBG_CMY_base_2Dcmap
from .base import CMAP2D


def RG_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to red and V to green. The blue channel is set to zero. See _RGB_base_2Dcmap for details.
    """
    return _RGB_base_2Dcmap(U, V, channnels='RG', **kwargs)

def RB_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to red and V to blue. The green channel is set to zero. See _RGB_base_2Dcmap for details.
    """
    return _RGB_base_2Dcmap(U, V, channnels='RB', **kwargs)

def GB_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to green and V to blue. The red channel is set to zero. See _RGB_base_2Dcmap for details.
    """
    return _RGB_base_2Dcmap(U, V, channnels='GB', **kwargs)

def CM_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to cyan and V to magenta. See _CMY_base_2Dcmap for details.
    """
    return _CMY_base_2Dcmap(U, V, channnels='CM', **kwargs)

def MY_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to magenta and V to yellow. See _CMY_base_2Dcmap for details.
    """
    return _CMY_base_2Dcmap(U, V, channnels='MY', **kwargs)

def CY_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to cyan and V to yellow. See _CMY_base_2Dcmap for details.
    """
    return _CMY_base_2Dcmap(U, V, channnels='CY', **kwargs)

def RC_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to red and V to cyan. See _RBG_CMY_base_2Dcmap for details.
    """
    return _RBG_CMY_base_2Dcmap(U, V, channnels='RC', **kwargs)

def GM_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to green and V to magenta. See _RBG_CMY_base_2Dcmap for details.
    """
    return _RBG_CMY_base_2Dcmap(U, V, channnels='GM', **kwargs)

def BY_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to blue and V to yellow. See _RBG_CMY_base_2Dcmap for details.
    """
    return _RBG_CMY_base_2Dcmap(U, V, channnels='BY', **kwargs)

def RM_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to red and V to magenta. See _RBG_CMY_base_2Dcmap for details.
    """
    return _RBG_CMY_base_2Dcmap(U, V, channnels='RM', **kwargs)

def RY_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to red and V to yellow. See _RBG_CMY_base_2Dcmap for details.
    """
    return _RBG_CMY_base_2Dcmap(U, V, channnels='RY', **kwargs)

def GC_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to green and V to cyan. See _RBG_CMY_base_2Dcmap for details.
    """
    return _RBG_CMY_base_2Dcmap(U, V, channnels='GC', **kwargs)

def GY_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to green and V to yellow. See _RBG_CMY_base_2Dcmap for details.
    """
    return _RBG_CMY_base_2Dcmap(U, V, channnels='GY', **kwargs)

def BC_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to blue and V to cyan. See _RBG_CMY_base_2Dcmap for details.
    """
    return _RBG_CMY_base_2Dcmap(U, V, channnels='BC', **kwargs) 

def BM_2Dcmap(U: ArrayLike, V: ArrayLike, **kwargs) -> NDArray:
    """ A 2D colormap that maps U to blue and V to magenta. See _RBG_CMY_base_2Dcmap for details.
    """
    return _RBG_CMY_base_2Dcmap(U, V, channnels='BM', **kwargs)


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


def get_2d_cmap(name: str) -> CMAP2D:
    """ Get a 2D colormap by name. The available colormaps are: 'RG', 'RB', 'GB', 'CM', 'MY', 'CY', 'RC', 'RM', 'RY', 'GC', 'GM', 'GY', 'BC', 'BM' and 'BY'.
    
    Parameters
    ----------
    name : str
        The name of the colormap to get. Must be two characters long out of R, G, B, C, M and Y. For exaple 'RB' or 'GC'.

    Returns
    -------
    CMAP2D
        The requested colormap as a function that takes U and V as input and returns an array of RGB colors.
    """

    name = name.upper()

    assert len(name) == 2 and all(c in 'RGBCMY' for c in name), "Colormap name must be two characters long, with each character one of R, G, B, C, M or Y."
    if name not in CMAPS:
        name = name[::-1] # try reversing the name, e.g. 'RG' -> 'GR'
        if name not in CMAPS:
            raise ValueError(f"Colormap '{name}' not found. Available colormaps are: {list(CMAPS.keys())}.")

    return CMAPS[name]

def show_2d_cmap(cmap: CMAP2D, ax:Optional[Axes] = None):
    """ Plot a 2D colormap on a square, using coordinates as values. The result can be used as a colorbar of sorts.
    
    Parameters
    ----------
    cmap_func : function
        A function that takes in two 1D arrays and returns a 1D array of colors values.
    ax : matplotlib.axes.Axes, optional
        The axes to plot on. If None, a new figure and axes will be created.
    """

    # Create a 2D array of values
    x = np.linspace(0, 1, 100)
    y = np.linspace(0, 1, 100)
    X, Y = np.meshgrid(x, y)
    c = cmap(X.flatten(), Y.flatten())

    # Reshape the first axis into a 2D array, leave the second axis as is (color channels)
    c = c.reshape(X.shape + (-1,))

    # Plot the colormap
    if ax is None:
        fig, ax = plt.subplots()
    ax.imshow(c, extent=(0, 1, 0, 1), origin='lower')
    ax.set_xlabel('U')
    ax.set_ylabel('V')
    ax.set_title(cmap.__name__) 