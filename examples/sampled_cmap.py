from importlib.resources import as_file, files
from pathlib import Path

import matplotlib.pyplot as plt

import cmap2d as c2d

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

image = files("cmap2d.external_data.colormap_explorer").joinpath("teuling_fig2.png")
with as_file(image) as image_path:
    image_cmap = c2d.make_cmap_from_image(
        image_path,
        origin="upper",
        name="teuling_fig2_from_image",
    )

registry_cmap = c2d.cm.teuling_fig2
info = c2d.cmap_info("teuling_fig2")

fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
c2d.show_2d_cmap(image_cmap, ax=axs[0], title="Loaded from PNG")
c2d.show_2d_cmap(registry_cmap, ax=axs[1], title=f"{info.display_name} - from registry")
c2d.show_2d_cmap(registry_cmap.lightened(0.3), ax=axs[2], title="Lightened")
fig.savefig(output_dir / "sampled_cmap.png", dpi=180, bbox_inches="tight")
plt.show()
