from matplotlib.colors import Normalize
import numpy as np

# typing imports
from typing import Callable, Optional
from numpy.typing import ArrayLike, NDArray


CMAP2D = Callable[..., NDArray]

def apply_normalization_1D(arr: ArrayLike, norm: Optional[Normalize] = None, 
                           vmin: Optional[float] = None, vmax: Optional[float] = None) -> NDArray:
    """ Apply normalization to a 1D array. The normalization can be specified either by providing a Normalize object or by providing min and max values.
    
    Parameters
    ----------
    arr : array-like
        The input array to normalize.
    norm : matplotlib.colors.Normalize, optional
        A Normalize object to use for normalization. If None, vmin and vmax will be used.
    vmin : float, optional
        The minimum value for normalization. Used if norm is None.
    vmax : float, optional
        The maximum value for normalization. Used if norm is None.
    
    Returns
    -------
    numpy.ndarray
        The normalized array.
    """

    # CHeck for conflicting normalization parameters
    if norm is not None and (vmin is not None or vmax is not None):
        raise ValueError("Cannot specify both norm and vmin/vmax for normalization.")

    # Ensure array
    arr = np.asarray(arr)
    
    # Apply normalization
    if norm is not None:
        return norm(arr)
    else:
        if vmin is None:
            vmin = np.min(arr)
        if vmax is None:
            vmax = np.max(arr)

        # Notmalize data
        if vmax == vmin:
            return np.zeros_like(arr, dtype=float)
        return (arr - vmin) / (vmax - vmin) # type: ignore (vmax and vmin are guaranteed to be floats here)

def apply_normalization(U: ArrayLike, V: ArrayLike, 
            unorm: Optional[Normalize] = None, vnorm: Optional[Normalize] = None, 
            umin: Optional[float] = None, umax: Optional[float] = None,
            vmin: Optional[float] = None, vmax: Optional[float] = None) -> tuple[NDArray, NDArray]:
    
    """ Apply normalization to the input arrays U and V. The normalization can be specified either by providing
    Normalize objects or by providing min and max values. The normalization is applied independently to U and V.
    """

    U_norm = apply_normalization_1D(U, norm=unorm, vmin=umin, vmax=umax)
    V_norm = apply_normalization_1D(V, norm=vnorm, vmin=vmin, vmax=vmax)

    return U_norm, V_norm