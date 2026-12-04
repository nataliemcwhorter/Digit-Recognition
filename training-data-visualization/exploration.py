import plt
import numpy as np
from hilbert import decode, encode
from sklearn.datasets import fetch_openml
import csv

num_dims = 2
num_bits = 5
amt_nums = 200

def load_digits(path, n_rows=amt_nums):
    only_label = None
    labels, rows = [], []
    iterations = 0
    with open(path) as f:
        next(f)
        for line in f:
            parts = line.strip().split(',')
            label = int(parts[0])
            iterations += 1
            if only_label is not None and label != only_label:
                continue
            labels.append(label)
            rows.append(np.array(parts[1:], dtype=np.uint8))
            if iterations >= n_rows:
                break
    if not rows:
        raise ValueError('No rows found with label %s' % only_label)
    images = np.array(rows).reshape(-1,28,28)
    images = np.pad(images, ((0,0),(2,2),(2,2)), constant_values=0)
    return np.array(labels), images

    '''data = np.loadtxt(path, delimiter=',', skiprows=1, max_rows=n_rows, dtype=np.uint8)
    data = np.atleast_2d(data)
    labels = data[:, 0].astype(int)
    images = data[:, 1:].reshape(-1,28,28)
    images = np.pad(images, ((0,0),(2,2),(2,2)), constant_values=0)
    return labels, images'''

def digit_to_locs(image, num_bits, threshold):
    side = 2**num_bits
    f = 32//side
    small = image.reshape(side, f, side, f).mean(axis=(1,3))
    locs = decode(np.arange(side * side, dtype=np.uint64), num_dims, num_bits).astype(int)
    ink = small[locs[:,1], locs[:,0]] > threshold * small.max()
    return locs[ink]

def digit_to_loc(image):
    h = np.arange(2**(num_bits * num_dims), dtype=np.uint64)
    locs = decode(h, num_dims, num_bits).astype(int)
    ink = image[locs[:,1], locs[:,0]] > 0
    return locs

def draw_curve(ax, num_bits, locs=None):
    if locs is None:
        max_h = 2**(num_bits*num_dims)
        locs = decode(np.arange(max_h), num_dims, num_bits)
    # Draw
    ax.plot(locs[:,0], locs[:,1], '.-')
    ax.set_aspect('equal')
    ax.set_title('%d bits per dimension' % (num_bits))
    ax.set_xlabel('dim 1')
    ax.set_ylabel('dim 2')

labels, images = load_digits("../digit-recognizer/train.csv", n_rows=amt_nums)

for name, (label, image) in enumerate(zip(labels, images)):
    thresh = 0.1
    for i in range(1, 10):
        fig = plt.figure(figsize=(16,4))
        for ii, num_bits in enumerate([2,3,4,5]):
            ax = fig.add_subplot(1,4,ii+1)
            draw_curve(ax, num_bits, digit_to_locs(image, num_bits, (thresh*i)))
            ax.invert_yaxis()
        fig.suptitle('label = %d' % label)
        plt.savefig('hilbert_curves/%d/%.1f/example_label%d_%d.png' % (label, thresh*i, label, name), bbox_inches='tight')
        plt.close(fig)
#digit_locs = [digit_to_locs(image) for image in images]
'''
name = 0
for name  in digit_locs:
    fig = plt.figure(figsize=(16,4))
    for ii in range(4):
        ax = fig.add_subplot(1,4,ii+1)
        draw_curve(ax, num_bits, digit_locs[ii])
    plt.savefig('example_' + str(name) + 'd.png', bbox_inches='tight')
    name += 1
'''