from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import cmap2d as c2d

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

u = np.linspace(0, 1, 220)
v = np.linspace(0, 1, 220)
U, V = np.meshgrid(u, v)

color_u = "#b70afc"
color_v = "#fc3c62"

examples = [
    (
        "top_scale=0.5, black background",
        c2d.make_two_colors_cmap(color_u, color_v, top_scale=0.5),
    ),
    (
        "top_scale=0.7, black background",
        c2d.make_two_colors_cmap(color_u, color_v, top_scale=0.7),
    ),
    (
        "top_scale=1.0, unclipped",
        c2d.make_two_colors_cmap(color_u, color_v, top_scale=1.0, clip=False),
    ),
    (
        "top_scale=0.7, white background",
        c2d.make_two_colors_cmap(color_u, color_v, background="white", top_scale=0.7),
    ),
]

fig, axs = plt.subplots(2, 2, figsize=(7, 7), constrained_layout=True)

for ax, (title, cmap) in zip(axs.flat, examples, strict=True):
    colors = cmap(U, V, umin=0, umax=1, vmin=0, vmax=1)
    ax.imshow(colors, origin="lower", extent=(0, 1, 0, 1))
    ax.set_title(title)
    ax.set_xlabel("U")
    ax.set_ylabel("V")

fig.savefig(output_dir / "two_color_construction.png", dpi=180, bbox_inches="tight")
plt.show()
