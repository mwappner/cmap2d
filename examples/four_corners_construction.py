from pathlib import Path

import matplotlib.pyplot as plt

import cmap2d as c2d

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

cmap = c2d.make_four_corners_cmap(
    c00="black",
    c10="tab:red",
    c01="tab:blue",
    c11="white",
    name="black-red-blue-white",
)

fig, ax = plt.subplots(figsize=(4, 4), layout="constrained")
c2d.show_2d_cmap(cmap, ax=ax, title="Four-corner constructor")
fig.savefig(output_dir / "four_corners_construction.png", dpi=180, bbox_inches="tight")
plt.show()
