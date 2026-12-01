"""
config.py - All the settings of the project.
Change a folder, an option or a parameter here: main.py, fft.py and utils.py stay the same.
"""

from pathlib import Path

# ---------------------------------------------------------------- Folders
PROJECT_FOLDER = Path(__file__).parent
DATA_FOLDER = PROJECT_FOLDER                 # images + manual masks
FIGURES_FOLDER = PROJECT_FOLDER / "figures"  # one subfolder per step
RESULTS_FOLDER = PROJECT_FOLDER / "results"  # .csv tables

# ---------------------------------------------------------------- Images
# 6 development images (to choose the settings), 3 test images (final result only).
# One patient per image, 2 Ly / 2 Mo / 2 PN for development, 1 of each for test.
IMAGES = {
    "lymphocyte__1604332836_052": "development",
    "monocyte__1604332699_048": "development",
    "segmented_neutrophil__1604315954_071": "development",
    "lymphocyte__1604368723_118": "development",
    "monocyte__1604276339_056": "development",
    "segmented_neutrophil__1604313532_014": "development",

    "lymphocyte__1604253483_036": "test",
    "monocyte__1604323433_090": "test",
    "segmented_neutrophil__1604369288_032": "test",
}
GROUPS = ["development", "test"]

MASK_KEYWORD = "annotated"   # mask file = image name + "annotated..." (e.g. ..._036annotated1.jpg)
MASK_THRESHOLD = 127         # JPG leaves grey pixels on the mask edge -> above 127 = nucleus

# ---------------------------------------------------------------- Step 2 - channels
# Colour image -> one grey image where the nucleus is bright (values 0-1).
CHANNELS = ["green_inverted", "red_inverted", "blue_inverted", "hematoxylin", "saturation"]

# ---------------------------------------------------------------- Step 3 - smoothing + threshold
SIGMAS = [0, 1, 2]           # Gaussian blur (0 = none)

USE_FFT_FILTER = True        # Fourier band-pass as one more smoothing option
FFT_LOW_CUTOFF = 0.0         # cycles/pixel, chosen with fft.py
FFT_HIGH_CUTOFF = 0.08       # cycles/pixel, chosen with fft.py
FFT_ORDER = 2                # Butterworth order: soft edge, no ringing

SMOOTHINGS = SIGMAS + (["fft"] if USE_FFT_FILTER else [])   # [0, 1, 2, "fft"]

THRESHOLD_METHODS = ["otsu", "multi_otsu", "kmeans"]
N_CLASSES = 3                # background / cytoplasm + red cells / nucleus

# ---------------------------------------------------------------- Step 4 - clean-up
OPENING_RADII = [1, 2, 3]    # check the range with the granulometry of fft.py
KEEP_OBJECT_MIN_FRACTION = 0.2   # also keep objects >= 20% of the biggest (neutrophil lobes)

# Recipe = (channel, smoothing, threshold, opening radius)
# 5 channels x 4 smoothings x 3 thresholds x 3 radii = 180 recipes
EXAMPLE_RECIPE = ("hematoxylin", 1, "otsu", 2)   # used in the step 4 figures

# ---------------------------------------------------------------- Step 6 - choice
RANKING_METRIC = "dice"      # "dice" or "iou" (higher = better)

# ---------------------------------------------------------------- Step 8 - noise (test images)
NOISE_LEVELS = [0, 0.02, 0.05, 0.1, 0.15, 0.2]   # std of the added Gaussian noise (image 0-1)
NOISE_REPEATS = 3            # noise is random -> repeat and average
RANDOM_SEED = 0              # same noise every run

# ---------------------------------------------------------------- Step 9 - ground truth (test images)
GT_CHANGES_PX = [-3, -2, -1, 0, 1, 2, 3]   # manual mask shrunk (-) or grown (+) by N pixels

# ---------------------------------------------------------------- Display
REFERENCE_COLOR = "lime"     # manual outline
ALGORITHM_COLOR = "red"      # automatic outline
CONTOUR_WIDTH = 1.5
FIGURE_DPI = 150