"""
fft.py - Study the DEVELOPMENT images before segmenting them (run before main.py).
Each part gives the reason for a setting in config.py:
    1. Histograms per region  -> which channel, 2 or 3 classes (Otsu / multi-Otsu, k-means)
    2. Background noise       -> how much to smooth, which noise levels to simulate
    3. Fourier spectrum       -> the frequency band (FFT_LOW_CUTOFF, FFT_HIGH_CUTOFF)
    4. Intensity profile      -> what smoothing does to the nucleus edge
    5. Granulometry           -> the opening radii (OPENING_RADII)
    6. Dice of every band     -> confirms the band chosen in 3
Figures in figures/step0_explore/, tables in results/.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

import config
import utils

CHANNEL_TO_SHOW = "hematoxylin"   # channel used for parts 3 to 5
LOW_CUTOFFS = [0, 0.005, 0.01, 0.02]
HIGH_CUTOFFS = [0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4]
JPEG_BLOCK_FREQUENCY = 1 / 8      # JPG works in 8x8 pixel blocks
PATCH_SIZE = 32                   # background patch for the noise
GRANULOMETRY_RADII = range(0, 11)
TEST_OPENING_RADIUS = 2           # clean-up used to score the bands

FOLDER = config.FIGURES_FOLDER / "step0_explore"


# ============================================================ 1. Histograms per region
def histogram_overlap(a, b, bins=50):
    """Shared area of two histograms (0 = separated, 1 = identical)."""
    h_a = np.histogram(a, bins=bins, range=(0, 1))[0] / len(a)
    h_b = np.histogram(b, bins=bins, range=(0, 1))[0] / len(b)
    return float(np.minimum(h_a, h_b).sum())


def figure_histograms(dev_data):
    """Rows = images, columns = channels; nucleus vs rest."""
    fig, axes = plt.subplots(len(dev_data), len(config.CHANNELS), squeeze=False,
                             figsize=(3.2 * len(config.CHANNELS), 2.3 * len(dev_data)))
    rows = []
    for i, d in enumerate(dev_data):
        for j, name in enumerate(config.CHANNELS):
            channel, mask = d["channels"][name], d["mask"]
            overlap = histogram_overlap(channel[mask], channel[~mask])
            rows.append({"image": d["name"], "channel": name, "overlap": overlap})
            ax = axes[i, j]
            bins = np.linspace(0, 1, 51)
            ax.hist(channel.ravel(), bins, color="black", histtype="step", label="all pixels")
            ax.hist(channel[~mask], bins, color="grey", alpha=0.5, label="rest")
            ax.hist(channel[mask], bins, color="purple", alpha=0.6, label="nucleus")
            ax.set_yscale("log")   # the nucleus is small compared to the rest
            ax.set_title(f"{name}  overlap={overlap:.2f}", fontsize=8)
            ax.tick_params(labelsize=6)
        axes[i, 0].set_ylabel(d["name"][:22], fontsize=7)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle("Histograms: nucleus (manual mask) vs rest - low overlap = good channel")
    plt.tight_layout()
    return fig, rows


# ============================================================ 2. Background noise
def flattest_patch(image):
    """Corner patch with the lowest variation (= background)."""
    s = PATCH_SIZE
    corners = [image[:s, :s], image[:s, -s:], image[-s:, :s], image[-s:, -s:]]
    return min(corners, key=lambda patch: patch.std()) / 255


def figure_noise(dev_data):
    """Background patch + histogram of its values."""
    fig, axes = plt.subplots(2, len(dev_data), figsize=(2.6 * len(dev_data), 5))
    rows = []
    for j, d in enumerate(dev_data):
        patch = flattest_patch(d["image"])
        variation = (patch - patch.mean(axis=(0, 1))).ravel()   # remove the colour of the background
        rows.append({"image": d["name"], "noise_std": float(variation.std())})
        utils.show(axes[0, j], patch, title=d["name"][:22])
        axes[1, j].hist(variation, bins=40, color="grey")
        axes[1, j].set_title(f"std = {variation.std():.3f}", fontsize=8)
        axes[1, j].tick_params(labelsize=6)
    fig.suptitle("Background noise: bell shape = Gaussian noise (-> Gaussian / Fourier), "
                 "isolated extreme values = impulse noise (-> median)", fontsize=9)
    plt.tight_layout()
    return fig, rows


# ============================================================ 3. Fourier spectrum
def radial_profile(values, frequencies, n_bins=100):
    """Mean and sum of values on rings of equal frequency."""
    bins = np.linspace(0, frequencies.max(), n_bins + 1)
    ring = np.digitize(frequencies.ravel(), bins) - 1
    sums = np.bincount(ring, weights=values.ravel(), minlength=n_bins + 1)[:n_bins]
    counts = np.bincount(ring, minlength=n_bins + 1)[:n_bins]
    return (bins[:-1] + bins[1:]) / 2, sums / np.maximum(counts, 1), sums


def nucleus_diameter(mask):
    """Diameter of a disk with the same area (pixels)."""
    return 2 * np.sqrt(mask.sum() / np.pi)


def figure_spectrum(channel, mask, title):
    """Channel | log spectrum | energy vs frequency."""
    spectrum = np.fft.fft2(channel)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    utils.show(axes[0], channel, mask, title=f"Channel: {CHANNEL_TO_SHOW}", gray=True)

    # fftshift: frequency 0 in the centre; log: the centre is much stronger than the rest
    axes[1].imshow(np.log1p(np.abs(np.fft.fftshift(spectrum))), cmap="magma",
                   extent=[-0.5, 0.5, 0.5, -0.5])
    for cutoff in HIGH_CUTOFFS:
        axes[1].add_patch(plt.Circle((0, 0), cutoff, fill=False, color="cyan", lw=0.6))
    axes[1].set_title("log |FFT|, circles = tested high cut-offs")
    axes[1].set_xlabel("cycles/pixel")

    freqs, mean_power, ring_power = radial_profile(np.abs(spectrum) ** 2,
                                                   utils.frequency_grid(channel.shape))
    ring_power[0] = 0   # frequency 0 = mean brightness, not a structure
    cumulative = np.cumsum(ring_power) / ring_power.sum() * 100
    axes[2].semilogy(freqs, mean_power, color="black")
    axes[2].set(xlabel="frequency (cycles/pixel)", ylabel="mean power (log)",
                title="Energy vs frequency")
    marks = [(1 / nucleus_diameter(mask), "1 / nucleus diameter", "purple"),
             (JPEG_BLOCK_FREQUENCY, "JPG 8x8 blocks", "red"),
             (config.FFT_HIGH_CUTOFF, "chosen cut-off", "green")]
    for f, label, colour in marks:
        axes[2].axvline(f, color=colour, ls="--", lw=1, label=f"{label} ({f:.3f})")
    axes[2].legend(fontsize=7, loc="lower left")
    twin = axes[2].twinx()
    twin.plot(freqs, cumulative, color="tab:blue")
    twin.set_ylabel("cumulative energy (%)", color="tab:blue")
    twin.set_ylim(0, 101)

    fig.suptitle(title)
    plt.tight_layout()
    return fig


def figure_filtered_all(dev_data):
    """Each image low-pass filtered at every tested cut-off."""
    n_cols = 1 + len(HIGH_CUTOFFS)
    fig = plt.figure(figsize=(1.9 * n_cols, 2.3 * len(dev_data)), layout="constrained")
    for row, d in zip(fig.subfigures(len(dev_data), 1), dev_data):
        channel = d["channels"][CHANNEL_TO_SHOW]
        images = [channel] + [utils.fft_bandpass(channel, 0, c) for c in HIGH_CUTOFFS]
        titles = ["original"] + [f"keep < {c}" for c in HIGH_CUTOFFS]
        for ax, image, title in zip(row.subplots(1, n_cols), images, titles):
            utils.show(ax, image, d["mask"], title=title, gray=True)
        row.suptitle(d["name"], fontsize=10, fontweight="bold")
    fig.suptitle(f"Fourier low-pass on {CHANNEL_TO_SHOW} (green = manual nucleus)")
    return fig


# ============================================================ 4. Intensity profile
def figure_profiles(dev_data):
    """Line through the nucleus centre: raw vs Gaussian vs Fourier."""
    fig, axes = plt.subplots(2, (len(dev_data) + 1) // 2, figsize=(15, 7), squeeze=False)
    for ax, d in zip(axes.ravel(), dev_data):
        channel = d["channels"][CHANNEL_TO_SHOW]
        row = int(ndimage.center_of_mass(d["mask"])[0])
        x = np.arange(channel.shape[1])
        ax.plot(x, channel[row], color="black", lw=0.8, label="raw")
        ax.plot(x, utils.gaussian_blur(channel, 2)[row], color="tab:blue", label="Gaussian sigma=2")
        ax.plot(x, utils.fft_bandpass(channel)[row], color="tab:orange", label="Fourier")
        ax.fill_between(x, 0, 1, where=d["mask"][row], color=config.REFERENCE_COLOR,
                        alpha=0.2, transform=ax.get_xaxis_transform(), label="manual nucleus")
        ax.set_title(d["name"], fontsize=8)
        ax.set(xlabel="x (pixels)", ylabel=CHANNEL_TO_SHOW)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Intensity along a line through the nucleus centre")
    plt.tight_layout()
    return fig


# ============================================================ 5. Granulometry
def granulometry(mask):
    """Area left (%) after openings of growing radius."""
    return [100 * utils.opening(mask, r).sum() / mask.sum() for r in GRANULOMETRY_RADII]


def figure_granulometry(dev_data):
    """Thresholded mask vs manual mask, area left vs radius."""
    fig, axes = plt.subplots(2, (len(dev_data) + 1) // 2, figsize=(14, 7), squeeze=False)
    for ax, d in zip(axes.ravel(), dev_data):
        thresholded = utils.THRESHOLD_FUNCTIONS["otsu"](d["channels"][CHANNEL_TO_SHOW])
        ax.plot(GRANULOMETRY_RADII, granulometry(thresholded), marker="o",
                label="Otsu mask: specks disappear first")
        ax.plot(GRANULOMETRY_RADII, granulometry(d["mask"]), marker="o",
                color=config.REFERENCE_COLOR, label="manual mask: when the nucleus breaks")
        for r in config.OPENING_RADII:
            ax.axvline(r, color="grey", ls=":", lw=0.8)
        ax.set(title=d["name"], xlabel="opening radius (pixels)", ylabel="area left (%)",
               ylim=(0, 102))
        ax.title.set_fontsize(8)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Granulometry on {CHANNEL_TO_SHOW} (dotted = radii tested in main.py)")
    plt.tight_layout()
    return fig


# ============================================================ 6. Dice of every band
def band_dice(dev_data, low, high):
    """Mean Dice of one band over all channels and thresholds."""
    scores = []
    for d in dev_data:
        for channel in config.CHANNELS:
            filtered = utils.fft_bandpass(d["channels"][channel], low, high)
            for method in config.THRESHOLD_METHODS:
                mask = utils.clean_up(utils.THRESHOLD_FUNCTIONS[method](filtered),
                                      TEST_OPENING_RADIUS)
                scores.append(utils.dice(mask, d["mask"]))
    return float(np.mean(scores))


def figure_band_scores(scores, best):
    """Heatmap of the mean Dice per band."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    image = ax.imshow(scores, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(HIGH_CUTOFFS)), [str(h) for h in HIGH_CUTOFFS])
    ax.set_yticks(range(len(LOW_CUTOFFS)), [str(l) for l in LOW_CUTOFFS])
    ax.set(xlabel="high cut-off (remove above)", ylabel="low cut-off (remove below)",
           title="Mean Dice of each band (red = best)")
    for i in range(len(LOW_CUTOFFS)):
        for j in range(len(HIGH_CUTOFFS)):
            ax.text(j, i, f"{scores[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="red" if (i, j) == best else "white")
    fig.colorbar(image, label="mean Dice (development)")
    return fig


# ============================================================ Main
def main():
    dev_data = utils.load_data("development")
    for d in dev_data:
        d["channels"] = utils.extract_channels(d["image"])
    print(f"{len(dev_data)} development images loaded")

    # 1. Histograms
    fig, overlap_rows = figure_histograms(dev_data)
    utils.save_figure(fig, FOLDER, "1_histograms")
    utils.save_table(overlap_rows, config.RESULTS_FOLDER / "step0_channel_overlap.csv")
    print("\n1. Mean nucleus/rest overlap per channel (lower = better):")
    for name in config.CHANNELS:
        mean = np.mean([r["overlap"] for r in overlap_rows if r["channel"] == name])
        print(f"   {name:15s} {mean:.2f}")

    # 2. Noise
    fig, noise_rows = figure_noise(dev_data)
    utils.save_figure(fig, FOLDER, "2_noise")
    utils.save_table(noise_rows, config.RESULTS_FOLDER / "step0_noise.csv")
    noise = np.mean([r["noise_std"] for r in noise_rows])
    print(f"\n2. Background noise std: {noise:.3f} (simulated levels: {config.NOISE_LEVELS})")

    # 3. Spectrum
    for d in dev_data:
        utils.save_figure(figure_spectrum(d["channels"][CHANNEL_TO_SHOW], d["mask"], d["name"]),
                          FOLDER, f"3_spectrum_{d['name']}")
    utils.save_figure(figure_filtered_all(dev_data), FOLDER, "3_filtered_all_images")
    diameter = np.mean([nucleus_diameter(d["mask"]) for d in dev_data])
    print(f"\n3. Mean nucleus diameter: {diameter:.0f} px -> 1/diameter = {1 / diameter:.3f} "
          f"cycles/px; JPG blocks at {JPEG_BLOCK_FREQUENCY:.3f}; "
          f"cut-off {config.FFT_HIGH_CUTOFF} keeps details > {1 / config.FFT_HIGH_CUTOFF:.0f} px")

    # 4. Profiles, 5. Granulometry
    utils.save_figure(figure_profiles(dev_data), FOLDER, "4_profiles")
    utils.save_figure(figure_granulometry(dev_data), FOLDER, "5_granulometry")
    print("\n4-5. Profiles and granulometry saved")

    # 6. Bands
    print("\n6. Testing every band (about a minute)...")
    scores = np.array([[band_dice(dev_data, low, high) for high in HIGH_CUTOFFS]
                       for low in LOW_CUTOFFS])
    i, j = np.unravel_index(np.argmax(scores), scores.shape)
    utils.save_figure(figure_band_scores(scores, (i, j)), FOLDER, "6_band_scores")
    utils.save_table([{"low_cutoff": low, "high_cutoff": high, "mean_dice": scores[a, b]}
                      for a, low in enumerate(LOW_CUTOFFS) for b, high in enumerate(HIGH_CUTOFFS)],
                     config.RESULTS_FOLDER / "step0_band_scores.csv")
    print(f"   Best band: low = {LOW_CUTOFFS[i]}, high = {HIGH_CUTOFFS[j]} "
          f"(Dice {scores[i, j]:.3f}) -> write it in config.py if you agree")


if __name__ == "__main__":
    main()