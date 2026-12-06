"""
utils.py - Functions used by main.py and fft.py.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")   # save figures, never open windows
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import io, color, exposure, filters, measure, morphology
from sklearn.cluster import KMeans

import config


# ---------------------------------------------------------------- Files
def load_data(group=None):
    """Images + manual masks (all, or one group)."""
    data = []
    for name, image_group in config.IMAGES.items():
        if group in (None, image_group):
            image = io.imread(next(config.FOLDER.glob(name + ".*")))[:, :, :3]
            mask = io.imread(next(config.FOLDER.glob(name + "*" + config.MASK_KEYWORD + "*")))
            if mask.ndim == 3:
                mask = mask[:, :, 0]
            data.append({"name": name, "group": image_group, "image": image,
                         "mask": mask > 127})   # JPG adds grey pixels on the edge
    return data


def save_figure(fig, folder, name):
    """Save as .png and close."""
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Segmentation
def extract_channels(image):
    """Grey images 0-1 where the nucleus is bright."""
    channels = {
        "red_inverted": 1 - image[:, :, 0] / 255,
        "green_inverted": 1 - image[:, :, 1] / 255,
        "blue_inverted": 1 - image[:, :, 2] / 255,
        "hematoxylin": exposure.rescale_intensity(color.rgb2hed(image)[:, :, 0], out_range=(0, 1)),
        "saturation": color.rgb2hsv(image)[:, :, 1],
    }
    return {name: channels[name] for name in config.CHANNELS}


def threshold(channel, sigma, method):
    """Gaussian filter, then threshold: nucleus = brightest class."""
    if sigma > 0:
        channel = filters.gaussian(channel, sigma=sigma)
    if method == "otsu":
        return channel > filters.threshold_otsu(channel)
    if method == "multi_otsu":
        return channel > filters.threshold_multiotsu(channel, classes=3)[-1]
    kmeans = KMeans(n_clusters=3, n_init=3, random_state=0).fit(channel.reshape(-1, 1))
    return (kmeans.labels_ == np.argmax(kmeans.cluster_centers_)).reshape(channel.shape)


def keep_main_object(mask):
    """Biggest object + objects >= KEEP_OBJECT_MIN_FRACTION of it."""
    labels = measure.label(mask)
    areas = np.bincount(labels.ravel())
    areas[0] = 0   # background
    return np.isin(labels, np.where(areas >= config.KEEP_OBJECT_MIN_FRACTION * areas.max())[0]) & mask


def opening_by_reconstruction(mask, radius):
    """Erosion, then reconstruction: removes the specks, keeps the exact outline."""
    seed = morphology.erosion(mask, morphology.disk(radius))
    return morphology.reconstruction(seed, mask).astype(bool)


def clean_up(mask, radius, reconstruction=False):
    """Opening, fill holes, keep main object (every stage)."""
    stages = {"threshold": mask}
    if reconstruction:
        stages["opening"] = opening_by_reconstruction(mask, radius)
    else:
        stages["opening"] = morphology.opening(mask, morphology.disk(radius))
    stages["fill holes"] = ndimage.binary_fill_holes(stages["opening"])
    stages["main object"] = keep_main_object(stages["fill holes"])
    return stages


def segment(channels, recipe):
    """Full recipe (channel, sigma, threshold, radius) -> final mask."""
    channel, sigma, method, radius = recipe
    return clean_up(threshold(channels[channel], sigma, method), radius)["main object"]


def recipe_name(recipe):
    return " | ".join(str(part) for part in recipe)


# ---------------------------------------------------------------- Metrics
def dice(a, b):
    return 2 * np.sum(a & b) / (a.sum() + b.sum())


def hd95(a, b):
    """95th percentile Hausdorff distance (pixels), as in medpy."""
    edge_a = a & ~morphology.erosion(a)
    edge_b = b & ~morphology.erosion(b)
    distances = np.concatenate([ndimage.distance_transform_edt(~edge_b)[edge_a],
                                ndimage.distance_transform_edt(~edge_a)[edge_b]])
    return np.percentile(distances, 95) if distances.size else np.nan


def metrics(prediction, reference):
    return {"dice": dice(prediction, reference),
            "iou": np.sum(prediction & reference) / np.sum(prediction | reference),
            "hd95": hd95(prediction, reference)}


# ---------------------------------------------------------------- Robustness
def add_noise(image, std, rng):
    """Gaussian noise (std relative to 0-1)."""
    noisy = image / 255 + rng.normal(0, std, image.shape)
    return (np.clip(noisy, 0, 1) * 255).astype(np.uint8)


def change_mask(mask, pixels):
    """Grow (+) or shrink (-) a mask by some pixels."""
    if pixels > 0:
        return morphology.dilation(mask, morphology.disk(pixels))
    return morphology.erosion(mask, morphology.disk(-pixels))


# ---------------------------------------------------------------- Figures
def figure_grid(masks, reference, title):
    """Thresholded masks: one row per channel, one column per (sigma, method)."""
    columns = [(s, m) for s in config.SIGMAS for m in config.THRESHOLD_METHODS]
    fig, axes = plt.subplots(len(config.CHANNELS), len(columns), figsize=(20, 9))
    for i, channel in enumerate(config.CHANNELS):
        for j, (sigma, method) in enumerate(columns):
            axes[i, j].imshow(masks[channel, sigma, method], cmap="gray")
            axes[i, j].contour(reference, [0.5], colors="lime")
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(channel, fontsize=8)
    for j, (sigma, method) in enumerate(columns):
        axes[0, j].set_title(f"sigma={sigma}\n{method}", fontsize=8)
    fig.suptitle(title)
    return fig



def figure_row(images, titles, suptitle, reference=None, predictions=None):
    """Row of images with manual (green) and automatic (red) outlines."""
    fig, axes = plt.subplots(1, len(images), figsize=(3 * len(images), 3.4), squeeze=False)
    for i, ax in enumerate(axes[0]):
        ax.imshow(images[i], cmap="gray" if images[i].ndim == 2 else None)
        if reference is not None:
            ax.contour(reference, [0.5], colors="lime")
        if predictions is not None and predictions[i].any():
            ax.contour(predictions[i], [0.5], colors="red")
        ax.set_title(titles[i], fontsize=8)
        ax.axis("off")
    fig.suptitle(suptitle)
    return fig


def figure_table(rows, title):
    """Table of scores (one row per image)."""
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(rows) + 0.8))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["image", "Dice", "IoU", "HD95 (px)"],
                     loc="center", colWidths=[0.55, 0.15, 0.15, 0.15])
    table.scale(1, 1.4)
    ax.set_title(title)
    return fig


def figure_curves(x, curves, xlabel, title):
    """One line per curve {name: y values}."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, y in curves.items():
        ax.plot(x, y, marker="o", label=name)
    ax.set(xlabel=xlabel, ylabel="mean Dice", ylim=(0, 1.02), title=title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    return fig


def figure_bars(labels, values, title):
    """Horizontal bars, first label at the top."""
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(labels) + 1))
    ax.barh(labels[::-1], values[::-1])
    ax.set(xlabel="mean Dice", xlim=(0, 1), title=title)
    ax.tick_params(axis="y", labelsize=7)
    return fig