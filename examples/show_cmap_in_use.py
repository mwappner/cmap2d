from pathlib import Path

import cmap2d as c2d

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

fig, _, _ = c2d.show_cmap_in_use("RG", kind="all")
fig.savefig(output_dir / "show_cmap_in_use.png", dpi=180, bbox_inches="tight") # type: ignore
