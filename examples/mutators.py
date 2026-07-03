from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import cmap2d as c2d

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

u = np.linspace(0, 1, 220)
v = np.linspace(0, 1, 220)
U, V = np.meshgrid(u, v)

cmap = c2d.get_2d_cmap("GY")

examples = [
    ("GY", cmap),
    ("swapped U/V", cmap.swapped()),
    ("flipped U", cmap.reversed_u()),
    ("flipped V", cmap.reversed_v()),
    ("flipped U and V", cmap.reversed_u().reversed_v()),
    ("lightened", cmap.lightened(0.45)),
    ("darkened", cmap.darkened(0.45)),
    ("desaturated", cmap.desaturated(0.75)),
    ("saturated", cmap.saturated(1.6)),
    ("alpha 0.7 on blue", cmap.with_alpha(0.7, background="blue")),
]

fig, axs = plt.subplots(2, 5, figsize=(14, 6), constrained_layout=True)

for ax, (title, cmap_variant) in zip(axs.ravel(), examples, strict=True):
    colors = cmap_variant(U, V, umin=0, umax=1, vmin=0, vmax=1)
    ax.imshow(colors, origin="lower", extent=(0, 1, 0, 1))
    ax.set_title(title)
    ax.set_xlabel("U")
    ax.set_ylabel("V")

fig.savefig(output_dir / "mutators.png", dpi=180, bbox_inches="tight")
plt.show()
