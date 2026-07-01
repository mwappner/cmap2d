from matplotlib.colors import Normalize
import numpy as np

# typing imports
from typing import  Optional
from numpy.typing import ArrayLike, NDArray

from .base import apply_normalization


def _combine_channels(ch1: NDArray, ch2: NDArray) -> tuple[NDArray, NDArray]:
    """ Combine ch1 and ch2 into a single channel, copy ch2 into the other channel. """
    combined = (ch1 + ch2) / 2
    # combined = np.maximum(ch1, ch2)
    other = ch2
    return combined, other

def _RBG_CMY_base_2Dcmap(U: ArrayLike, V: ArrayLike, channnels: str = 'RC',
            unorm: Optional[Normalize] = None, vnorm: Optional[Normalize] = None, 
            umin: Optional[float] = None, umax: Optional[float] = None,
            vmin: Optional[float] = None, vmax: Optional[float] = None) -> NDArray:
    """ A simple 2D colormap that maps U to red and V to green. The blue channel is set to zero.
    
    Parameters
    ----------
    U : array-like
        The values to map to the red channel.
    V : array-like
        The values to map to the green channel.
    channnels : str, optional
        A string of length 2 that specifies which channels to use for U and V. The first character specifies the channel
        for U and must be one of 'R', 'G' or 'B', and the second character specifies the channel for V and must be one of
        'C', 'M' or 'Y'. Default: 'RC'.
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
    assert channnels in ['RC', 'RM', 'RY', 'GC', 'GM', 'GY', 'BC', 'BM', 'BY'], "Channels must be one of 'RC', 'RM', 'RY', 'GC', 'GM', 'GY', 'BC', 'BM', or 'BY'."
    ch1, ch2 = channnels

    # channel one encodes RGB
    R = U_norm if ch1 == 'R' else np.zeros_like(U_norm)
    G = U_norm if ch1 == 'G' else np.zeros_like(U_norm)
    B = U_norm if ch1 == 'B' else np.zeros_like(U_norm)

    # channel two encodes CMY
    C = V_norm if ch2 == 'C' else np.zeros_like(U_norm)
    M = V_norm if ch2 == 'M' else np.zeros_like(U_norm)
    Y = V_norm if ch2 == 'Y' else np.zeros_like(U_norm)

    # Convert CMY to RGB: 
    # non intersecting case just copies C, M or Y into the corresponding RBG channels
    # intersecting case, something like 'RM', where both write into the red channel: we take the average of the two channels for the red channel,
    # and copy the same value into the blue channel
    if ch1 == 'R':
        if ch2 == 'C':
            G = C
            B = C
        elif ch2 == 'M':
            R, B = _combine_channels(R, M)
        elif ch2 == 'Y':
            R, G = _combine_channels(R, Y)
    elif ch1 == 'G':
        if ch2 == 'M':
            R = M
            B = M
        elif ch2 == 'C':
            G, B = _combine_channels(G, C)
        elif ch2 == 'Y':
            G, R = _combine_channels(G, Y)
    elif ch1 == 'B':
        if ch2 == 'Y':
            R = Y
            G = Y
        elif ch2 == 'C':
            B, G = _combine_channels(B, C)
        elif ch2 == 'M':
            B, R = _combine_channels(B, M)

    return np.stack([R, G, B], axis=-1)