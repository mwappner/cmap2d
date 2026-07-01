from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import cmap2d as c2d

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

x = np.linspace(-2, 2, 200)
y = np.linspace(-2, 2, 200)
X, Y = np.meshgrid(x, y)

# make toy data UV be cos and sine with some scales over the X and Y axes
U = np.cos(2 * np.pi * X) + np.sin(2 * np.pi * Y)
V = np.sin(2 * np.pi * X) + np.cos(2 * np.pi * Y)

cmap = c2d.get_2d_cmap("RG")
C = cmap(U, V)

fig, ax = plt.subplots()
ax.imshow(C, origin="lower", extent=(-2, 2, -2, 2))
ax.set_xlabel("U")
ax.set_ylabel("V")
ax.set_title("RG 2D colormap")
c2d.add_2d_colorbar(ax, cmap, xlabel="U", ylabel="V", size=0.15)

fig.savefig(output_dir / "basic_usage.png", dpi=180, bbox_inches="tight")
plt.show()
