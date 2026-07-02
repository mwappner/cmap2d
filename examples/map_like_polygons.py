from pathlib import Path

import matplotlib.pyplot as plt

import cmap2d as c2d

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

cmap = c2d.make_two_colors_cmap(color_u = "#b70afc", color_v = "#f51441", top_scale=0.7)
fig, _, _ = c2d.show_cmap_in_use(cmap, kind="map")

fig.savefig(output_dir / "map_like_polygons.png", dpi=180, bbox_inches="tight") # type: ignore
plt.show()
