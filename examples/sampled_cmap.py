from pathlib import Path

import matplotlib.pyplot as plt

import cmap2d as c2d

output_dir = Path("examples/output")
output_dir.mkdir(parents=True, exist_ok=True)

base = c2d.cm.RG
lut = c2d.sample_cmap(base, n=64)

sampled = c2d.make_sampled_cmap(
    lut,
    interpolation="linear",
    origin="lower",
    name="sampled-RG",
)

fig, axs = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
c2d.show_2d_cmap(base, ax=axs[0], title="Analytic RG")
c2d.show_2d_cmap(sampled, ax=axs[1], title="Sampled RG")
fig.savefig(output_dir / "sampled_cmap.png", dpi=180, bbox_inches="tight")
plt.show()
