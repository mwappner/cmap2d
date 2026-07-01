from matplotlib.colors import Normalize
import numpy as np

# typing imports
from typing import  Optional
from numpy.typing import ArrayLike, NDArray

from .base import apply_normalization

def _RGB_base_2Dcmap(U: ArrayLike, V: ArrayLike, channnels: str = 'RG',
            unorm: Optional[Normalize] = None, vnorm: Optional[Normalize] = None, 
            umin: Optional[float] = None, umax: Optional[float] = None,
            vmin: Optional[float] = None, vmax: Optional[float] = None) -> NDArray:
    """ A simple 2D colormap that maps U and V to two of the RGB channels, and sets the third channel to zero. The
    channels to use for U and V can be specified by the `channels` parameter. The normalization can be specified
    either by providing Normalize objects or by providing min and max values. The normalization is applied
    independently to U and V.
    
    Parameters
    ----------
    U : array-like
        The values to map to the red channel.
    V : array-like
        The values to map to the green channel.
    channnels : str, optional
        A string of length 2 that specifies which channels to use for U and V. The first character specifies the channel
        for U and the second character specifies the channel for V. Each character must be one of 'R', 'G', or 'B'.
        Default: 'RG'.
    unorm, vnorm : matplotlib.colors.Normalize, optional
        The normalization to apply to U and V respectively. If None, a linear normalization will be applied using the min
        and max of U and V. Default: None.
    umin, umax : float, optional
        The minimum and maximum values for the first color coordinate. If None, they will be set to the max and min of U.
        If both this and unorm are provided, raise ValueError. Default: None.
    vmin, vmax : float, optional
        The minimum and maximum values for the second color coordinate. If None, they will be set to the max and min of V.
        If both this and vnorm are provided, raise ValueError. Default: None.

    Returns
    -------
    numpy.ndarray
        An array of shape (N, 3) where N is the number of input points, and each row is an RGB color.

    Raises
    ------
    ValueError
        If both unorm and one or both of umin and umax) are provided, or if both vnorm and one or both of vmin and vmax are provided.
    """

    # Normalize input values to [0, 1]
    U_norm, V_norm = apply_normalization(U, V, unorm=unorm, vnorm=vnorm, umin=umin, umax=umax, vmin=vmin, vmax=vmax)
    
    # Set color channels
    assert channnels in ['RG', 'RB', 'GB'], "Channels must be one of 'RG', 'RB', or 'GB'."
    ch1, ch2 = channnels

    R = U_norm if ch1 == 'R' else (V_norm if ch2 == 'R' else np.zeros_like(U_norm))
    G = U_norm if ch1 == 'G' else (V_norm if ch2 == 'G' else np.zeros_like(U_norm))
    B = U_norm if ch1 == 'B' else (V_norm if ch2 == 'B' else np.zeros_like(U_norm))

    return np.stack([R, G, B], axis=-1)