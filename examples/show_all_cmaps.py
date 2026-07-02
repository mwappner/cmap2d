from pathlib import Path

import matplotlib.pyplot as plt

import cmap2d as c2d

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

fig, _ = c2d.show_2d_cmaps()

fig2, ax = plt.subplots()
c2d.show_2d_cmap("RG", ax=ax)

fig.savefig(output_dir / "show_all_cmaps.png", dpi=180, bbox_inches="tight")
fig2.savefig(output_dir / "show_2d_cmap_string.png", dpi=180, bbox_inches="tight")
plt.show()
