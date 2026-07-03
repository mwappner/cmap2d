from pathlib import Path

import matplotlib.pyplot as plt

import cmap2d as c2d

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

cmap = c2d.make_two_colors_cmap(color_u = "#b70afc", color_v = "#f51441", top_scale=0.7)
fig, ax, cbar_ax = c2d.show_cmap_in_use(cmap, kind="map")

fig.set_facecolor("#282c37")

ax_color = "#ececec"
cbar_ax.tick_params(axis="both", colors=ax_color)
cbar_ax.xaxis.label.set_color(ax_color)
cbar_ax.yaxis.label.set_color(ax_color)
for spine in cbar_ax.spines.values():
    spine.set_edgecolor(ax_color)

ax.set_title("Countries in SA by birth rate and population", color=ax_color)

fig.savefig(output_dir / "cmap_on_countries.png", dpi=180, bbox_inches="tight") # type: ignore
plt.show()
