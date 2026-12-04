import os
import numpy as np
import matplotlib.pyplot as plt
from hilbert import decode

num_dims = 4


def load_digits(path):
    # output.csv: no header, no label, one 784-value row per image
    rows = np.loadtxt(path, delimiter=",", dtype=np.uint8, ndmin=2)
    images = rows.reshape(-1, 28, 28)

    # The code assumes light ink on a dark background (like MNIST).
    # Flip any image that is dark ink on a light background.
    invert = images.mean(axis=(1, 2)) > 127
    images[invert] = 255 - images[invert]

    return np.pad(images, ((0, 0), (2, 2), (2, 2)), constant_values=0)


def digit_to_locs(image, num_bits, threshold):
    side = 2**num_bits
    f = 32 // side
    small = image.reshape(side, f, side, f).mean(axis=(1, 3))
    locs = decode(np.arange(side * side, dtype=np.uint64), num_dims, num_bits).astype(int)
    ink = small[locs[:, 1], locs[:, 0]] > threshold * small.max()
    return locs[ink]


def draw_curve(ax, num_bits, locs=None):
    if locs is None:
        max_h = 2**(num_bits * num_dims)
        locs = decode(np.arange(max_h), num_dims, num_bits)
    ax.plot(locs[:, 0], locs[:, 1], '.-')
    ax.set_aspect('equal')
    ax.set_title('%d bits per dimension' % num_bits)
    ax.set_xlabel('dim 1')
    ax.set_ylabel('dim 2')


images = load_digits("output.csv")

for name, image in enumerate(images):
    for i in range(1, 10):
        thresh = 0.1 * i
        out_dir = f"hilbert_curves/{thresh:.1f}"
        os.makedirs(out_dir, exist_ok=True)

        fig = plt.figure(figsize=(16, 4))
        for ii, num_bits in enumerate([2, 3, 4, 5]):
            ax = fig.add_subplot(1, 4, ii + 1)
            draw_curve(ax, num_bits, digit_to_locs(image, num_bits, thresh))
            ax.invert_yaxis()
        fig.suptitle(f"image {name}")
        fig.savefig(f"{out_dir}/example_label_{name}.png", bbox_inches="tight")
        plt.close(fig)