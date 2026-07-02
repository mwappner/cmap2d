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

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

u = np.linspace(0, 1, 200)
v = np.linspace(0, 1, 200)
U, V = np.meshgrid(u, v)

cmap = c2d.get_2d_cmap("RG")
C = cmap(U, V)

fig, ax = plt.subplots()
ax.imshow(C, origin="lower", extent=(0, 1, 0, 1))
ax.set_xlabel("U")
ax.set_ylabel("V")
ax.set_title("RG 2D colormap")
c2d.add_2d_colorbar(ax, cmap, xlabel="U", ylabel="V")

fig.savefig(output_dir / "basic_usage.png", dpi=180, bbox_inches="tight")
plt.show()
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

## Two-Color Maps

```python
cmap = c2d.make_two_colors_cmap("tab:blue", "tab:orange", background="black")
```

The API is still V0 and may change.
