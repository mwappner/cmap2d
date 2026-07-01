from matplotlib.colors import Normalize
import numpy as np

# typing imports
from typing import  Optional
from numpy.typing import ArrayLike, NDArray

from .base import apply_normalization


def _combine_two_channels(ch1: NDArray, ch2: NDArray) -> NDArray:
    """ Combine two C, M or Y channels encoded in arrays of shape (N, 3). To do so, average the RGB channel that both
    input channelswrite into, and copy the same value into the other RGB channel. For example, if ch1 is a C channel
    that writes into G and B, and ch2 is an M channel that writes into R and B, then we average the B channel of ch1
    and ch2 to get the new B channel, and copy this value into the R channel (which is the other channel that ch2
    writes into).
    """

    assert ch1.shape == ch2.shape, "Input channels must have the same shape."
    assert ch1.shape[1] == 3, "Input channels must have shape (N, 3)."

    out = np.zeros_like(ch1)
    for i in range(3):
        c1 = ch1[:, i]
        c2 = ch2[:, i]

        if any(c1 > 0):
            # ch1 writes into this channel. If ch2 also writes into this channel, average the two channels. Otherwise, just copy ch1.
            if any(c2 > 0):
                out[:, i] = (c1 + c2) / 2
                # out[:, i] = np.maximum(c1, c2)
            else:
                out[:, i] = c1
        else:
            # ch1 does not write into this channel, just write ch2 into this channel
            out[:, i] = c2
    
    return out

def _CMY_base_2Dcmap(U: ArrayLike, V: ArrayLike, channnels: str = 'CM',
            unorm: Optional[Normalize] = None, vnorm: Optional[Normalize] = None, 
            umin: Optional[float] = None, umax: Optional[float] = None,
            vmin: Optional[float] = None, vmax: Optional[float] = None) -> NDArray:
    """ A simple 2D colormap that maps U and V to two of the CMY channels, and sets the third channel to zero. The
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
    assert channnels in ['CM', 'MY', 'CY'], "Channels must be one of 'CM', 'MY', or 'CY'."
    ch1, ch2 = channnels

    C = U_norm if ch1 == 'C' else (V_norm if ch2 == 'C' else np.zeros_like(U_norm))
    M = U_norm if ch1 == 'M' else (V_norm if ch2 == 'M' else np.zeros_like(U_norm))
    Y = U_norm if ch1 == 'Y' else (V_norm if ch2 == 'Y' else np.zeros_like(U_norm))

    # Convert CMY to RGB
    C = np.stack([np.zeros_like(C), C, C], axis=-1) # C writes into G and B
    M = np.stack([M, np.zeros_like(M), M], axis=-1) # M writes into R and B
    Y = np.stack([Y, Y, np.zeros_like(Y)], axis=-1) # Y writes into R and G

    # Combine channels
    CM = _combine_two_channels(C, M)
    RGB = _combine_two_channels(CM, Y)

    return RGB