import matplotlib.pyplot as plt
import numpy as np

import cmap2d as c2d


def main() -> None:
    u = np.linspace(0, 1, 200)
    v = np.linspace(0, 1, 200)
    U, V = np.meshgrid(u, v)

    cmap = c2d.get_2d_cmap("RG")
    C = cmap(U, V)

    fig, ax = plt.subplots()
    ax.imshow(C, origin="lower", extent=(0, 1, 0, 1))
    ax.set_xlabel("U")
    ax.set_ylabel("V")
    ax.set_title("RG 2D colormap")
    c2d.add_2d_colorbar(ax, cmap, xlabel="U", ylabel="V")
    plt.show()


if __name__ == "__main__":
    main()
