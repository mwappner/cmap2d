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
]

fig, axs = plt.subplots(1, len(examples), figsize=(14, 3), constrained_layout=True)

for ax, (title, cmap_variant) in zip(axs, examples, strict=True):
    colors = cmap_variant(U, V, umin=0, umax=1, vmin=0, vmax=1)
    ax.imshow(colors, origin="lower", extent=(0, 1, 0, 1))
    ax.set_title(title)
    ax.set_xlabel("U")
    ax.set_ylabel("V")

fig.savefig(output_dir / "mutators.png", dpi=180, bbox_inches="tight")
plt.show()
