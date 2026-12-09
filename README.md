# Leukocyte nucleus segmentation on blood smears

Elise Caillat, Maria Gomez - Master 2 Bioimaging, Medical Image Analysis (2026)

We segment the nucleus of white blood cells automatically and test how reliable the method is.

## Data

We used 9 images from the dataset of Yarıkan et al. (Sci Data 2026;13:417), May-Grünwald-Giemsa smears, 368 x 368 px:

- 6 development images, to choose the settings
- 3 test images, only for the final result

Each cell type (lymphocyte, monocyte, neutrophil) is in both groups. We traced the nucleus by hand in GIMP to get the manual masks.

## Files

- `config.py`: all the settings (images, channels, filters, thresholds...)
- `utils.py`: the functions (loading, segmentation, metrics, figures)
- `fft.py`: diagnosis of the development images (contrast, noise, blur, object sizes). It justifies the settings in `config.py`.
- `main.py`: the full pipeline

## How to run

1. Install the libraries: `python -m pip install -r requirements.txt`
2. Put the images and their masks in the same folder as the scripts. A mask has the name of its image + `annotated` (e.g. `lymphocyte__1604253483_036annotated1.jpg`).
3. Run `python fft.py`, then `python main.py`.

All the figures are saved in `figures/`, one folder per step.

## Pipeline

1. Colour image to one grey channel (5 tested)
2. Gaussian filter (sigma 0, 1 or 2)
3. Threshold: Otsu, multi-Otsu or k-means
4. Clean-up: opening (radius 1 to 6), fill holes, keep the main object

We test every combination (270) on the development images and choose the best one (Dice). Only this recipe is then applied to the test images (Dice, IoU, HD95, best and worst case). We also check what each step brings, and test the sensitivity to noise and to the manual mask.

## Use of AI

We used AI (Claude) to make better figures, to organise this README, and to check if something was failing in the code. We also used it to translate and write correctly in English, as it is not our native language.