"""
utils.py - The functions of the project, used by main.py and fft.py.
Loading, colour channels, smoothing, threshold, clean-up, metrics, figures.
"""

import csv
import itertools

import numpy as np
import matplotlib
matplotlib.use("Agg")   # save figures to files, never open windows
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import io, color, exposure, filters, measure, morphology

import config


# ---------------------------------------------------------------- Loading and saving
def load_data(group=None):
    """Image/mask pairs as dicts (all, or one group)."""
    data = []
    for name, image_group in config.IMAGES.items():
        if group not in (None, image_group):
            continue
        image = io.imread(next(config.DATA_FOLDER.glob(f"{name}.*")))[:, :, :3]
        mask = io.imread(next(config.DATA_FOLDER.glob(f"{name}*{config.MASK_KEYWORD}*")))
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        # JPG leaves grey pixels on the mask edge
        data.append({"name": name, "group": image_group, "image": image,
                     "mask": mask > config.MASK_THRESHOLD})
    return data


def save_figure(fig, folder, file_name):
    """Save as .png and close."""
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{file_name}.png", dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def save_table(rows, path):
    """List of dicts -> .csv."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- Step 2 - channels
def extract_channels(image):
    """Grey images 0-1, nucleus bright."""
    rgb = image / 255
    channels = {
        "red_inverted": 1 - rgb[:, :, 0],
        "green_inverted": 1 - rgb[:, :, 1],
        "blue_inverted": 1 - rgb[:, :, 2],
        # rgb2hed is made for H&E; on MGG it captures the blue/purple stain
        "hematoxylin": exposure.rescale_intensity(color.rgb2hed(image)[:, :, 0], out_range=(0, 1)),
        "saturation": color.rgb2hsv(image)[:, :, 1],
    }
    return {name: channels[name] for name in config.CHANNELS}


# ---------------------------------------------------------------- Step 3 - smoothing + threshold
def gaussian_blur(channel, sigma):
    """Gaussian blur (sigma 0 = none)."""
    return channel if sigma == 0 else filters.gaussian(channel, sigma=sigma)


def frequency_grid(shape):
    """Frequency of each FFT pixel (cycles/pixel)."""
    return np.hypot(*np.meshgrid(np.fft.fftfreq(shape[0]), np.fft.fftfreq(shape[1]), indexing="ij"))


def fft_bandpass(channel, low=None, high=None):
    """Butterworth band-pass, rescaled 0-1."""
    low = config.FFT_LOW_CUTOFF if low is None else low
    high = config.FFT_HIGH_CUTOFF if high is None else high
    f = frequency_grid(channel.shape)
    # Butterworth = soft edge; a hard cut creates ringing
    band = 1 / (1 + (f / high) ** (2 * config.FFT_ORDER))
    if low > 0:
        band *= 1 - 1 / (1 + (f / low) ** (2 * config.FFT_ORDER))
    filtered = np.real(np.fft.ifft2(np.fft.fft2(channel) * band))
    return exposure.rescale_intensity(filtered, out_range=(0, 1))


def smooth(channel, smoothing):
    """Gaussian (number) or Fourier ("fft")."""
    return fft_bandpass(channel) if smoothing == "fft" else gaussian_blur(channel, smoothing)


def smoothing_name(smoothing):
    """'fft' or 'sigma=1'."""
    return "fft" if smoothing == "fft" else f"sigma={smoothing}"


def threshold_kmeans(channel, n_iterations=20):
    """K-means on intensities, brightest cluster."""
    values = channel.ravel()
    centres = np.quantile(values, (np.arange(config.N_CLASSES) + 0.5) / config.N_CLASSES)
    for _ in range(n_iterations):
        labels = np.argmin(np.abs(values[:, None] - centres), axis=1)   # closest centre
        centres = np.array([values[labels == k].mean() if np.any(labels == k) else centres[k]
                            for k in range(config.N_CLASSES)])
    return (labels == np.argmax(centres)).reshape(channel.shape)


THRESHOLD_FUNCTIONS = {
    "otsu": lambda c: c > filters.threshold_otsu(c),
    "multi_otsu": lambda c: c > filters.threshold_multiotsu(c, classes=config.N_CLASSES)[-1],
    "kmeans": threshold_kmeans,
}


def smooth_and_threshold(channel, smoothing, method):
    """Smooth then threshold."""
    return THRESHOLD_FUNCTIONS[method](smooth(channel, smoothing))


# ---------------------------------------------------------------- Step 4 - clean-up
def opening(mask, radius):
    """Opening with a disk."""
    return ndimage.binary_opening(mask, structure=morphology.disk(radius))


def opening_by_reconstruction(mask, radius):
    """Erosion, then rebuild the surviving objects."""
    # removes the same small objects as the opening, but keeps the exact outline
    marker = ndimage.binary_erosion(mask, structure=morphology.disk(radius))
    return morphology.reconstruction(marker.astype(np.uint8), mask.astype(np.uint8)) > 0


def keep_main_object(mask):
    """Biggest object + objects >= fraction of it."""
    labels = measure.label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0   # background
    return (sizes >= config.KEEP_OBJECT_MIN_FRACTION * sizes.max())[labels] & mask


def clean_up_stages(mask, radius, opening_method="opening"):
    """Every clean-up stage (dict)."""
    opened = opening(mask, radius) if opening_method == "opening" else opening_by_reconstruction(mask, radius)
    filled = ndimage.binary_fill_holes(opened)
    return {"threshold": mask, "opening": opened, "fill holes": filled,
            "main object": keep_main_object(filled)}


def clean_up(mask, radius, opening_method="opening"):
    """Opening, fill holes, keep main object."""
    return clean_up_stages(mask, radius, opening_method)["main object"]


# ---------------------------------------------------------------- Step 5 - metrics
def dice(prediction, reference):
    """Dice (1 = perfect)."""
    return 2 * (prediction & reference).sum() / max(prediction.sum() + reference.sum(), 1)


def hd95(prediction, reference):
    """95th percentile Hausdorff distance (pixels)."""
    if not prediction.any() or not reference.any():
        return float("nan")
    edge_p = prediction & ~ndimage.binary_erosion(prediction)
    edge_r = reference & ~ndimage.binary_erosion(reference)
    # distance of each outline pixel to the closest outline pixel of the other mask
    distances = np.concatenate([ndimage.distance_transform_edt(~edge_r)[edge_p],
                                ndimage.distance_transform_edt(~edge_p)[edge_r]])
    return float(np.percentile(distances, 95))


def compute_metrics(prediction, reference):
    """Dice, IoU, HD95."""
    return {"dice": dice(prediction, reference),
            "iou": (prediction & reference).sum() / max((prediction | reference).sum(), 1),
            "hd95": hd95(prediction, reference)}


# ---------------------------------------------------------------- Step 6 - recipes
def all_recipes():
    """Every (channel, smoothing, threshold, radius)."""
    return list(itertools.product(config.CHANNELS, config.SMOOTHINGS,
                                  config.THRESHOLD_METHODS, config.OPENING_RADII))


def recipe_name(recipe):
    """'hematoxylin | sigma=1 | otsu | r=2'."""
    return f"{recipe[0]} | {smoothing_name(recipe[1])} | {recipe[2]} | r={recipe[3]}"


def segment(channels, recipe, opening_method="opening"):
    """Full recipe on one image."""
    channel, smoothing, threshold, radius = recipe
    return clean_up(smooth_and_threshold(channels[channel], smoothing, threshold), radius, opening_method)


def mean_per_recipe(results, group, metric):
    """Mean score per recipe on one group, best first."""
    scores = {}
    for row in results:
        if row["group"] == group:
            recipe = (row["channel"], row["smoothing"], row["threshold"], row["radius"])
            scores.setdefault(recipe, []).append(row[metric])
    return sorted(((r, float(np.mean(s))) for r, s in scores.items()), key=lambda x: -x[1])


# ---------------------------------------------------------------- Steps 8-9 - noise, ground truth
def add_noise(image, std, rng):
    """Gaussian noise (std relative to 0-1)."""
    return (np.clip(image / 255 + rng.normal(0, std, image.shape), 0, 1) * 255).astype(np.uint8)


def change_mask(mask, pixels):
    """Grow (+) or shrink (-) a mask."""
    if pixels == 0:
        return mask
    operation = ndimage.binary_dilation if pixels > 0 else ndimage.binary_erosion
    return operation(mask, structure=morphology.disk(abs(pixels)))


# ---------------------------------------------------------------- Figures
def show(ax, image, reference=None, prediction=None, title="", gray=False):
    """One panel: image + manual (green) / automatic (red) outline."""
    ax.imshow(image, cmap="gray" if gray else None)
    for mask, colour in [(reference, config.REFERENCE_COLOR), (prediction, config.ALGORITHM_COLOR)]:
        if mask is not None and mask.any():
            ax.contour(mask, levels=[0.5], colors=colour, linewidths=config.CONTOUR_WIDTH)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def figure_row(panels, suptitle):
    """Row of panels, each a dict of show() arguments."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.4), squeeze=False)
    for ax, panel in zip(axes[0], panels):
        show(ax, **panel)
    fig.suptitle(suptitle)
    return fig


def figure_step1(image, mask, title):
    """Image | mask | overlay."""
    return figure_row([dict(image=image, title="Image"),
                       dict(image=mask, gray=True, title="Manual mask"),
                       dict(image=image, reference=mask, title="Overlay")], title)


def figure_step2(image, mask, channels, title):
    """Image + every channel."""
    return figure_row([dict(image=image, title="Image")] +
                      [dict(image=c, reference=mask, gray=True, title=n) for n, c in channels.items()], title)


def figure_step4(image, stages, reference, title):
    """Image + each clean-up stage."""
    return figure_row([dict(image=image, title="Image")] +
                      [dict(image=m, reference=reference, gray=True, title=n) for n, m in stages.items()], title)


def figure_result(image, reference, prediction, scores, title):
    """Outlines + Dice / IoU / HD95."""
    return figure_row([dict(image=image, reference=reference, prediction=prediction,
                            title=f"Dice={scores['dice']:.3f}  IoU={scores['iou']:.3f}  "
                                  f"HD95={scores['hd95']:.1f} px")], title)


def figure_examples(images, references, predictions, titles, suptitle):
    """Row of images with outlines."""
    return figure_row([dict(image=i, reference=r, prediction=p, title=t)
                       for i, r, p, t in zip(images, references, predictions, titles)], suptitle)


def figure_step3(masks, reference, title):
    """Grid: channel x (smoothing, threshold)."""
    columns = list(itertools.product(config.SMOOTHINGS, config.THRESHOLD_METHODS))
    fig, axes = plt.subplots(len(config.CHANNELS), len(columns), squeeze=False,
                             figsize=(1.8 * len(columns), 1.9 * len(config.CHANNELS)))
    for i, channel in enumerate(config.CHANNELS):
        for j, (smoothing, method) in enumerate(columns):
            show(axes[i, j], masks[(channel, smoothing, method)], reference, gray=True,
                 title=f"{smoothing_name(smoothing)}\n{method}" if i == 0 else "")
        axes[i, 0].text(-0.1, 0.5, channel, transform=axes[i, 0].transAxes,
                        rotation=90, ha="right", va="center", fontsize=8)
    fig.suptitle(title)
    return fig


def figure_bars(labels, series, xlabel, title):
    """Horizontal bars, one colour per series {name: values}."""
    y = np.arange(len(labels))[::-1]   # first label at the top
    height = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(labels) * len(series) + 1.2))
    for k, (name, values) in enumerate(series.items()):
        ax.barh(y + (len(series) / 2 - k - 0.5) * height, values, height=height, label=name)
    ax.set_yticks(y, labels, fontsize=7)
    ax.set(xlabel=xlabel, xlim=(0, 1), title=title)
    ax.grid(alpha=0.3, axis="x")
    if len(series) > 1:
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    return fig


def figure_ranking(ranking, title, n_shown=20):
    """Best recipes."""
    return figure_bars([recipe_name(r) for r, _ in ranking[:n_shown]],
                       {"": [s for _, s in ranking[:n_shown]]}, f"mean {config.RANKING_METRIC}", title)


def figure_ablation(rows, metric):
    """Each variant of the chosen recipe, development vs test."""
    return figure_bars([r["variant"] for r in rows],
                       {g: [r[f"{g}_{metric}"] for r in rows] for g in config.GROUPS},
                       f"mean {metric}", "What each step brings")


def figure_curves(x_values, curves, x_label, y_label, title):
    """One line per curve {name: y values}."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, y_values in curves.items():
        ax.plot(x_values, y_values, marker="o", label=name)
    ax.set(xlabel=x_label, ylabel=y_label, ylim=(0, 1.02), title=title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    return fig


def figure_all_recipes(ranking, title):
    """Score of every recipe, sorted."""
    fig = figure_curves(range(1, len(ranking) + 1), {f"best: {recipe_name(ranking[0][0])}":
                        [s for _, s in ranking]}, "recipe rank (1 = best)",
                        f"mean {config.RANKING_METRIC}", title)
    return fig


def figure_parameter_effects(results, group, metric):
    """Box plot of the scores for each option."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    for ax, parameter in zip(axes, ["channel", "smoothing", "threshold", "radius"]):
        per_option = {}
        for row in results:
            if row["group"] == group:
                per_option.setdefault(str(row[parameter]), []).append(row[metric])
        ax.boxplot(list(per_option.values()))
        ax.set_xticks(range(1, len(per_option) + 1), list(per_option), rotation=30, fontsize=8)
        ax.set(ylim=(0, 1.02), title=parameter, ylabel=f"{metric} ({group})")
    fig.suptitle("Effect of each choice (each box = every recipe using that option)")
    plt.tight_layout()
    return fig


def figure_score_table(rows, title):
    """Score table as a figure (for the slides)."""
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(rows) + 0.8))
    ax.axis("off")
    table = ax.table(cellText=[[r["image"], f"{r['dice']:.3f}", f"{r['iou']:.3f}", f"{r['hd95']:.1f}"]
                               for r in rows],
                     colLabels=["image", "dice", "iou", "hd95"], loc="center",
                     colWidths=[0.55, 0.15, 0.15, 0.15])
    table.scale(1, 1.4)
    ax.set_title(title)
    return fig