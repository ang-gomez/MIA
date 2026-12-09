"""
config.py - All the settings. Each choice comes from the diagnosis in fft.py.
"""
from pathlib import Path

FOLDER = Path(__file__).parent              # images + manual masks
FIGURES_FOLDER = FOLDER / "figures"
RESULTS_FOLDER = FOLDER / "results"

# 6 development images (choose the settings), 3 test images (final result)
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
MASK_KEYWORD = "annotated"     # mask file = image name + "annotated1.jpg"

# 1. Contrast: blue separates the nucleus the least (kept to check it in main.py)
CHANNELS = ["green_inverted", "red_inverted", "blue_inverted", "hematoxylin", "saturation"]
THRESHOLD_METHODS = ["otsu", "multi_otsu", "kmeans"]   # 3 classes: background / cytoplasm / nucleus

# 2-3. Noise is Gaussian (no impulse noise) and edges are already blurred -> small Gaussian filters
SIGMAS = [0, 1, 2]

# 4. Sizes: radii that remove the specks without breaking the nucleus
OPENING_RADII = [1, 2, 3, 4, 5, 6]
KEEP_OBJECT_MIN_FRACTION = 0.2   # keep neutrophil lobes >= 20% of the biggest object

# Robustness (test images)
NOISE_LEVELS = [0, 0.02, 0.05, 0.1, 0.15, 0.2]   # std of the added Gaussian noise
GT_CHANGES_PX = [-3, -2, -1, 0, 1, 2, 3]        # manual mask shrunk (-) or grown (+)