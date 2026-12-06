"""
fft.py - Diagnosis of the development images (run before main.py).
    1. Contrast -> which channel, how many classes
    2. Noise    -> which filter (Gaussian or median)
    3. Blur     -> how much we can filter
    4. Sizes    -> opening radii
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import filters, morphology

import config
import utils

FOLDER = config.FIGURES_FOLDER / "step0_diagnosis"


def overlap(a, b):
    """Histogram intersection: 0 = separated, 1 = identical."""
    h_a = np.histogram(a, 50, (0, 1))[0] / len(a)
    h_b = np.histogram(b, 50, (0, 1))[0] / len(b)
    return np.minimum(h_a, h_b).sum()


def contrast(data):
    """Histograms nucleus vs rest. Returns the channel that separates best."""
    fig, axes = plt.subplots(len(data), len(config.CHANNELS), figsize=(16, 14))
    scores = {name: [] for name in config.CHANNELS}
    for i, d in enumerate(data):
        for j, name in enumerate(config.CHANNELS):
            c, m = d["channels"][name], d["mask"]
            scores[name].append(overlap(c[m], c[~m]))
            axes[i, j].hist(c.ravel(), 50, (0, 1), color="black", histtype="step", log=True)
            axes[i, j].hist(c[~m], 50, (0, 1), color="grey", log=True)
            axes[i, j].hist(c[m], 50, (0, 1), color="purple", alpha=0.7, log=True)
            axes[i, j].set_title(f"{name}  overlap={scores[name][-1]:.2f}", fontsize=8)
    fig.suptitle("1. Contrast: nucleus (purple) vs rest (grey); black = all pixels (count the peaks)")
    utils.save_figure(fig, FOLDER, "1_contrast")

    print("1. Contrast (overlap, lower = better)")
    for name in scores:
        print(f"   {name:15s} {np.mean(scores[name]):.2f}")
    return min(scores, key=lambda name: np.mean(scores[name]))


def radial_power(channel):
    """Mean FFT power on rings of equal frequency."""
    power = np.abs(np.fft.fft2(channel)) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(channel.shape[0]), np.fft.fftfreq(channel.shape[1]),
                         indexing="ij")
    frequency = np.sqrt(fx ** 2 + fy ** 2)   # cycles/pixel
    rings = np.linspace(0, 0.5, 51)
    mean_power = [power[(frequency >= r) & (frequency < r + 0.01)].mean() for r in rings[:-1]]
    return rings[:-1], mean_power


def noise(data, channel):
    """Noise inside the nucleus (histogram, impulses, SNR) and spectrum."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    stds, impulses, snrs = [], [], []
    for d in data:
        c, m = d["channels"][channel], d["mask"]
        inside = morphology.erosion(m, morphology.disk(5))   # away from the blurred edge
        values = c[inside] - np.round(c[inside].mean() * 255) / 255   # pixels are k/255
        stds.append(values.std())
        impulses.append(np.mean(np.abs(c - filters.median(c)) > 5 * stds[-1]))
        snrs.append((c[m].mean() - c[~m].mean()) / stds[-1])

        axes[0].hist(values, np.arange(-30.5, 31) / 255, histtype="step", label=d["name"])
        axes[1].semilogy(*radial_power(c))
    axes[0].set(title="Inside the nucleus: bell = Gaussian noise", xlabel="value - mean")
    axes[0].legend(fontsize=5)
    axes[1].axvline(1 / 8, color="red", ls="--", label="JPG 8x8 blocks")
    axes[1].set(title="Spectrum: flat tail = white noise", xlabel="frequency (cycles/pixel)")
    axes[1].legend(fontsize=7)
    fig.suptitle("2. Noise")
    utils.save_figure(fig, FOLDER, "2_noise")

    print(f"2. Noise std = {np.mean(stds):.3f} (upper bound: includes chromatin texture)")
    print(f"   impulse pixels = {100 * np.mean(impulses):.2f} %")
    print(f"   SNR = {np.mean(snrs):.0f}")
    if np.mean(impulses) < 0.001:
        print("   -> no impulse noise: Gaussian filter, no median filter")
    else:
        print("   -> impulse noise present: a median filter should be tested")


def edge_width(profile, edge):
    """10-90% rise distance of an edge (pixels)."""
    segment = profile[max(edge - 15, 0):edge + 15]
    if segment[0] > segment[-1]:
        segment = segment[::-1]   # falling edge
    low, high = segment.min(), segment.max()
    return np.argmax(segment >= low + 0.9 * (high - low)) - np.argmax(segment >= low + 0.1 * (high - low))


def blur(data, channel):
    """Intensity profile through the nucleus centre + edge width."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    widths = []
    for ax, d in zip(axes.ravel(), data):
        c = d["channels"][channel]
        row = int(ndimage.center_of_mass(d["mask"])[0])
        columns = np.where(d["mask"][row])[0]
        widths.append((edge_width(c[row], columns[0]) + edge_width(c[row], columns[-1])) / 2)

        ax.plot(c[row], "k", lw=0.8, label="raw")
        for sigma in config.SIGMAS[1:]:
            ax.plot(filters.gaussian(c, sigma=sigma)[row], label=f"sigma={sigma}")
        ax.axvline(columns[0], color="lime")
        ax.axvline(columns[-1], color="lime")
        ax.set_title(f"{d['name']}  edge = {widths[-1]:.1f} px", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("3. Blur: profile through the nucleus (green = manual edges)")
    utils.save_figure(fig, FOLDER, "3_blur")

    # a step blurred by a Gaussian of std s has a 10-90% width of 2.56 s
    blur_sigma = np.mean(widths) / 2.56
    print(f"3. Blur: edge = {np.mean(widths):.1f} px (= Gaussian blur of sigma {blur_sigma:.1f})")
    for sigma in config.SIGMAS[1:]:
        print(f"   + filter sigma={sigma} -> edge = {2.56 * np.hypot(blur_sigma, sigma):.1f} px")


def sizes(data, channel):
    """Granulometry: area left after openings of growing radius."""
    radii = range(11)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    manual_left = []
    for ax, d in zip(axes.ravel(), data):
        otsu = utils.threshold(d["channels"][channel], 0, "otsu")
        for mask, label in [(otsu, "Otsu mask"), (d["mask"], "manual mask")]:
            area = [100 * morphology.opening(mask, morphology.disk(r)).sum() / mask.sum() for r in radii]
            ax.plot(radii, area, marker="o", label=label)
        manual_left.append(area)
        for r in config.OPENING_RADII:
            ax.axvline(r, color="grey", ls=":")
        ax.set(title=d["name"], xlabel="opening radius", ylabel="area left (%)", ylim=(0, 102))
        ax.title.set_fontsize(8)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("4. Granulometry: specks disappear first, the nucleus later")
    utils.save_figure(fig, FOLDER, "4_sizes")

    print("4. Sizes: manual nucleus left after the opening (worst image)")
    for r in config.OPENING_RADII:
        print(f"   r={r}: {min(area[r] for area in manual_left):.1f} %")


data = utils.load_data("development")
for d in data:
    d["channels"] = utils.extract_channels(d["image"])
best = contrast(data)
print(f"   -> best channel: {best}\n")
noise(data, "green_inverted")   # linear channel: same scale as the noise added in main.py step 8
blur(data, best)
sizes(data, best)