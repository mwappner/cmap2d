# cmap2d

Small utilities for creating, transforming, visualizing, and using two-dimensional colormaps.

## Installation

For local development:

```bash
pip install -e ".[dev]"
```

## Basic Usage

```python
import numpy as np
import matplotlib.pyplot as plt
import cmap2d as c2d

u = np.linspace(0, 1, 200)
v = np.linspace(0, 1, 200)
U, V = np.meshgrid(u, v)

cmap = c2d.get_2d_cmap("RG")
C = cmap(U, V)

fig, ax = plt.subplots()
ax.imshow(C, origin="lower", extent=(0, 1, 0, 1))
c2d.add_2d_colorbar(ax, cmap, xlabel="U", ylabel="V")
plt.show()
```

## Inspect Colormaps

```python
c2d.show_2d_cmap(c2d.get_2d_cmap("RG"))
c2d.show_2d_cmaps()
```

## Two-Color Maps

```python
cmap = c2d.make_two_colors_cmap("tab:blue", "tab:orange", background="black")
```

The API is still V0 and may change.
