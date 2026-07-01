from dataclasses import dataclass

import numpy as np

# typing imports
from numpy.typing import NDArray

from .cmap2d import Cmap2D


@dataclass(frozen=True, kw_only=True)
class RGBCmap2D(Cmap2D):
    """Callable 2D colormap using two RGB channels as color axes.

    An ``RGBCmap2D`` maps two scalar coordinates, ``U`` and ``V``, to RGB colors.
    Instances are callable:

        colors = cmap(U, V)

    ``U`` and ``V`` may be scalars or array-like objects. They are normalized
    independently to the unit interval before being mapped to colors. Inputs are
    broadcast against each other, and the output has shape
    ``broadcast(U, V).shape + (3,)``.

    The ``channels`` field selects which RGB channel is controlled by each
    coordinate. For example, with ``channels="GB"``, normalized U controls green,
    normalized V controls blue, and red is set to zero.

    Calling
    -------
    cmap(U, V, *, unorm=None, vnorm=None, umin=None, umax=None,
        vmin=None, vmax=None)

    U, V : array-like
        Values to map to colors.
    unorm, vnorm : matplotlib.colors.Normalize, optional
        Call-time normalizers for U and V. These override stored normalization
        defaults for the corresponding coordinate.
    umin, umax, vmin, vmax : float, optional
        Call-time normalization extents. These override stored extent defaults for
        the corresponding coordinate.

    Returns
    -------
    numpy.ndarray
        RGB colors with shape ``broadcast(U, V).shape + (3,)``.

    Construction Parameters
    -----------------------
    channels : {"RG", "RB", "GB"}, default: "RG"
        Two-character RGB channel specification. The first character specifies the
        RGB channel controlled by U, and the second specifies the RGB channel
        controlled by V.
    name : str, optional
        Human-readable colormap name.
    description : str, optional
        Short user-facing description of the colormap.
    umin, umax : float, optional
        Stored default extent for the U coordinate.
    vmin, vmax : float, optional
        Stored default extent for the V coordinate.
    unorm, vnorm : matplotlib.colors.Normalize, optional
        Stored default normalizers for U and V.

    Notes
    -----
    Colormap objects are immutable. Methods such as ``with_extents()``,
    ``with_norms()``, ``swapped()``, ``reversed_u()``, and ``reversed_v()`` return
    new colormap objects and leave the original unchanged.
    """

    channels: str = 'RG'

    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        # Set color channels
        if self.channels not in ['RG', 'RB', 'GB']:
            raise ValueError("Channels must be one of 'RG', 'RB', or 'GB'.")
        ch1, ch2 = self.channels

        R = U_norm if ch1 == 'R' else (V_norm if ch2 == 'R' else np.zeros_like(U_norm))
        G = U_norm if ch1 == 'G' else (V_norm if ch2 == 'G' else np.zeros_like(U_norm))
        B = U_norm if ch1 == 'B' else (V_norm if ch2 == 'B' else np.zeros_like(U_norm))

        return np.stack([R, G, B], axis=-1)


def _combine_two_channels(ch1: NDArray, ch2: NDArray) -> NDArray:
    """ Combine two C, M or Y channels encoded in arrays of shape (N, 3). To do so, average the RGB channel that both
    input channels write into, and copy the same value into the other RGB channel. For example, if ch1 is a C channel
    that writes into G and B, and ch2 is an M channel that writes into R and B, then we average the B channel of ch1
    and ch2 to get the new B channel, and copy this value into the R channel (which is the other channel that ch2
    writes into).
    """

    if ch1.shape != ch2.shape:
        raise ValueError("Input channels must have the same shape.")
    if ch1.shape[-1] != 3:
        raise ValueError("Input channels must have shape (..., 3).")

    out = np.zeros_like(ch1)
    for i in range(3):
        c1 = ch1[..., i]
        c2 = ch2[..., i]

        if np.any(c1 > 0):
            # ch1 writes into this channel. If ch2 also writes into this channel, average the two channels. Otherwise, just copy ch1.
            if np.any(c2 > 0):
                out[..., i] = (c1 + c2) / 2
                # out[..., i] = np.maximum(c1, c2)
            else:
                out[..., i] = c1
        else:
            # ch1 does not write into this channel, just write ch2 into this channel
            out[..., i] = c2
    
    return out

@dataclass(frozen=True, kw_only=True)
class CMYCmap2D(Cmap2D):
    """Callable 2D colormap using two CMY channels as color axes.

    A ``CMYCmap2D`` maps two scalar coordinates, ``U`` and ``V``, to RGB colors.
    Instances are callable:

        colors = cmap(U, V)

    ``U`` and ``V`` may be scalars or array-like objects. They are normalized
    independently to the unit interval before being mapped to colors. Inputs are
    broadcast against each other, and the output has shape
    ``broadcast(U, V).shape + (3,)``.

    The ``channels`` field selects which CMY color axis is controlled by each
    coordinate. The selected CMY channels are converted to RGB before returning the
    colors. For example, with ``channels="CY"``, normalized U controls cyan and
    normalized V controls yellow.

    Calling
    -------
    cmap(U, V, *, unorm=None, vnorm=None, umin=None, umax=None,
        vmin=None, vmax=None)

    U, V : array-like
        Values to map to colors.
    unorm, vnorm : matplotlib.colors.Normalize, optional
        Call-time normalizers for U and V. These override stored normalization
        defaults for the corresponding coordinate.
    umin, umax, vmin, vmax : float, optional
        Call-time normalization extents. These override stored extent defaults for
        the corresponding coordinate.

    Returns
    -------
    numpy.ndarray
        RGB colors with shape ``broadcast(U, V).shape + (3,)``.

    Construction Parameters
    -----------------------
    channels : {"CM", "CY", "MY"}, default: "CM"
        Two-character CMY channel specification. The first character specifies the
        CMY color axis controlled by U, and the second specifies the CMY color axis
        controlled by V.
    name : str, optional
        Human-readable colormap name.
    description : str, optional
        Short user-facing description of the colormap.
    umin, umax : float, optional
        Stored default extent for the U coordinate.
    vmin, vmax : float, optional
        Stored default extent for the V coordinate.
    unorm, vnorm : matplotlib.colors.Normalize, optional
        Stored default normalizers for U and V.

    Notes
    -----
    Colormap objects are immutable. Methods such as ``with_extents()``,
    ``with_norms()``, ``swapped()``, ``reversed_u()``, and ``reversed_v()`` return
    new colormap objects and leave the original unchanged.
    """

    channels: str = 'CM'

    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        # Set color channels
        if self.channels not in ['CM', 'MY', 'CY']:
            raise ValueError("Channels must be one of 'CM', 'MY', or 'CY'.")
        ch1, ch2 = self.channels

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


def _combine_channels(ch1: NDArray, ch2: NDArray) -> tuple[NDArray, NDArray]:
    """ Combine ch1 and ch2 into a single channel, copy ch2 into the other channel. """
    combined = (ch1 + ch2) / 2
    # combined = np.maximum(ch1, ch2)
    other = ch2
    return combined, other

@dataclass(frozen=True, kw_only=True)
class RGBCMYCmap2D(Cmap2D):
    """Callable 2D colormap using one RGB channel and one CMY channel.

    An ``RGBCMYCmap2D`` maps two scalar coordinates, ``U`` and ``V``, to RGB
    colors. Instances are callable:

        colors = cmap(U, V)

    ``U`` and ``V`` may be scalars or array-like objects. They are normalized
    independently to the unit interval before being mapped to colors. Inputs are
    broadcast against each other, and the output has shape
    ``broadcast(U, V).shape + (3,)``.

    The ``channels`` field selects one RGB channel for U and one CMY color axis for
    V. The CMY axis is converted to RGB before returning the colors. For example,
    with ``channels="RY"``, normalized U controls red and normalized V controls
    yellow. When both axes contribute to the same RGB channel, that shared channel
    is combined using the package's built-in averaging rule.

    Calling
    -------
    cmap(U, V, *, unorm=None, vnorm=None, umin=None, umax=None,
        vmin=None, vmax=None)

    U, V : array-like
        Values to map to colors.
    unorm, vnorm : matplotlib.colors.Normalize, optional
        Call-time normalizers for U and V. These override stored normalization
        defaults for the corresponding coordinate.
    umin, umax, vmin, vmax : float, optional
        Call-time normalization extents. These override stored extent defaults for
        the corresponding coordinate.

    Returns
    -------
    numpy.ndarray
        RGB colors with shape ``broadcast(U, V).shape + (3,)``.

    Construction Parameters
    -----------------------
    channels : {"RC", "RM", "RY", "GC", "GM", "GY", "BC", "BM", "BY"}, default: "RC"
        Two-character channel specification. The first character specifies the RGB
        channel controlled by U, and the second specifies the CMY color axis
        controlled by V.
    name : str, optional
        Human-readable colormap name.
    description : str, optional
        Short user-facing description of the colormap.
    umin, umax : float, optional
        Stored default extent for the U coordinate.
    vmin, vmax : float, optional
        Stored default extent for the V coordinate.
    unorm, vnorm : matplotlib.colors.Normalize, optional
        Stored default normalizers for U and V.

    Notes
    -----
    Colormap objects are immutable. Methods such as ``with_extents()``,
    ``with_norms()``, ``swapped()``, ``reversed_u()``, and ``reversed_v()`` return
    new colormap objects and leave the original unchanged.
    """

    channels: str = 'RC'

    def _map_normalized(self, U_norm: NDArray, V_norm: NDArray) -> NDArray:
        # Set color channels
        if self.channels not in ['RC', 'RM', 'RY', 'GC', 'GM', 'GY', 'BC', 'BM', 'BY']:
            raise ValueError("Channels must be one of 'RC', 'RM', 'RY', 'GC', 'GM', 'GY', 'BC', 'BM', or 'BY'.")
        ch1, ch2 = self.channels

        # channel one encodes RGB
        R = U_norm if ch1 == 'R' else np.zeros_like(U_norm)
        G = U_norm if ch1 == 'G' else np.zeros_like(U_norm)
        B = U_norm if ch1 == 'B' else np.zeros_like(U_norm)

        # channel two encodes CMY
        C = V_norm if ch2 == 'C' else np.zeros_like(U_norm)
        M = V_norm if ch2 == 'M' else np.zeros_like(U_norm)
        Y = V_norm if ch2 == 'Y' else np.zeros_like(U_norm)

        # Convert CMY to RGB: 
        # non intersecting case just copies C, M or Y into the corresponding RGB channels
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
