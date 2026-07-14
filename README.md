# cmap2d

Small utilities for creating, transforming, visualizing, and using two-dimensional colormaps.

## Installation

For local development:

```bash
pip install -e ".[dev]"
```

## Basic Usage

```python
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import cmap2d as c2d

X, Y = np.meshgrid(np.linspace(0, 2, 200), np.linspace(0, 2, 200))
U = np.cos(2 * np.pi * X) + np.sin(2 * np.pi * Y)
V = np.sin(2 * np.pi * X) + np.cos(2 * np.pi * Y)

cmap = c2d.get_2d_cmap("RG")
C = cmap(U, V)

fig, ax = plt.subplots()
ax.imshow(C)
ax.set_xlabel("U")
ax.set_ylabel("V")
ax.set_title("RG 2D colormap")
c2d.add_2d_colorbar(ax, cmap, xlabel="U", ylabel="V", extent=c2d.extent_from_data(U, V))

```

![Basic usage output](examples/output/basic_usage.png)

## Inspect Colormaps

```python
c2d.show_2d_cmap(c2d.get_2d_cmap("RG"))
c2d.show_2d_cmaps()
```

More runnable, notebook-cell-style examples live in `examples/` and save figures
to `examples/output/`.

## Show Colormaps In Use

```python
fig, ax, cbar_ax = c2d.show_cmap_in_use("RG", kind="voronoi")
```

## Appearance Mutators

Colormaps are immutable. Appearance transformations return new colormap objects:

```python
cmap = c2d.cm.RG

GR = cmap.swapped()
reversed_u = cmap.reversed_u
reversed_v = cmap.reversed_v
lighter = cmap.lightened(0.4)
darker = cmap.darkened(0.4)
desat = cmap.desaturated(0.7)
on_blue = cmap.with_alpha(0.7, background="blue")
```

## Two-Color Maps

```python
cmap = c2d.make_two_colors_cmap("tab:blue", "tab:orange", background="black")
```

## Four-Corner Colormaps

You can define a 2D colormap by specifying the four colors at the corners of the
U/V plane:

```python
cmap = c2d.make_four_corners_cmap(
    c00="black",      # U=0, V=0
    c10="tab:red",    # U=1, V=0
    c01="tab:blue",   # U=0, V=1
    c11="white",      # U=1, V=1
)
```

The colors are interpolated in CIELab space.

## Sampled/Image-Based Colormaps

A 2D colormap can also be backed by a sampled image/LUT:

```python
lut = c2d.sample_cmap(c2d.cm.RG, n=128)
sampled = c2d.make_sampled_cmap(lut)

from_image = c2d.make_cmap_from_image("my_2d_cmap.png")
```

LUTs use shape `(n_v, n_u, 3)` or `(n_v, n_u, 4)`, where the first axis is V and
the second axis is U.
