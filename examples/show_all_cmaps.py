from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import cmap2d as c2d

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

categories = ["RGB", "CMY", "RGB-CMY", "ColorMap Explorer"]
ncols = 6
tile_size = 2.2
title_height = 0.35

row_plan = []
for category in categories:
    names = c2d.list_2d_cmaps(category=category)
    nrows = (len(names) + ncols - 1) // ncols
    row_plan.append((category, names, nrows))

total_rows = sum(nrows + 1 for _, _, nrows in row_plan)
height_ratios = []
for _, _, nrows in row_plan:
    height_ratios.append(title_height)
    height_ratios.extend([1] * nrows)

fig = plt.figure(figsize=(ncols * tile_size, total_rows * tile_size * 0.9), layout='constrained')
grid = GridSpec(total_rows, ncols, figure=fig, height_ratios=height_ratios)

row = 0
for category, names, nrows in row_plan:
    title_ax = fig.add_subplot(grid[row, :])
    title_ax.axis("off")
    title_ax.text(0, 0.5, category, fontsize=14, fontweight="bold", va="center")
    row += 1

    for i in range(nrows * ncols):
        ax = fig.add_subplot(grid[row + i // ncols, i % ncols])
        if i >= len(names):
            ax.axis("off")
            continue
        name = names[i]
        c2d.show_2d_cmap(name, ax=ax, n=96, title=name)

    row += nrows

fig.savefig(output_dir / "show_all_cmaps.png", dpi=180, bbox_inches="tight")
plt.show()
