"""
main.py - Full pipeline (run after fft.py). All the figures go to figures/.
    1. Load
    2. Channels          
    3. Threshold 
    4. Clean-up
    5. Score every recipe 
    6. Best on development -> test                                     
    7. What each step brings          
    8. Noise: does filtering help?  
    9. Manual mask variability
"""
import itertools

import numpy as np

import config
import utils

# setup
F = config.FIGURES_FOLDER
data = utils.load_data()
development = [d for d in data if d["group"] == "development"]
test = [d for d in data if d["group"] == "test"]

# 1-2. images, manual masks and channels
for d in data:
    d["channels"] = utils.extract_channels(d["image"])
    fig = utils.figure_row([d["image"], d["mask"]], ["image", "manual mask"], d["name"], d["mask"])
    utils.save_figure(fig, F / "step1_load", d["name"])
    fig = utils.figure_row(list(d["channels"].values()), config.CHANNELS, d["name"], d["mask"])
    utils.save_figure(fig, F / "step2_channels", d["name"])

# 3-4. Every recipe = (channel, sigma, threshold method, opening radius)
#list of 270 combinations
recipes = list(itertools.product(config.CHANNELS, config.SIGMAS,
                                 config.THRESHOLD_METHODS, config.OPENING_RADII))
#segment each development image with each recipe
for d in development:
    d["thresholded"], d["result"] = {}, {}
    for channel, sigma, method, radius in recipes:
        if (channel, sigma, method) not in d["thresholded"]:
            d["thresholded"][channel, sigma, method] = utils.threshold(d["channels"][channel], sigma, method)
        mask = d["thresholded"][channel, sigma, method]
        d["result"][channel, sigma, method, radius] = utils.clean_up(mask, radius)["main object"]

    utils.save_figure(utils.figure_grid(d["thresholded"], d["mask"], d["name"]), F / "step3_threshold", d["name"])
    stages = utils.clean_up(d["thresholded"]["hematoxylin", 0, "otsu"], 2)
    fig = utils.figure_row(list(stages.values()), list(stages), "hematoxylin | 0 | otsu | 2", d["mask"])
    utils.save_figure(fig, F / "step4_cleanup", d["name"])
print(f"{len(development)} development images, {len(recipes)} recipes")

# 5. mean Dice of every recipe on the development images
mean_dice = {}
for recipe in recipes:
    mean_dice[recipe] = np.mean([utils.dice(d["result"][recipe], d["mask"]) for d in development])
ranking = sorted(recipes, key=lambda r: mean_dice[r], reverse=True)
close = [r for r in recipes if mean_dice[r] >= mean_dice[ranking[0]] - 0.01]
print(f"{len(close)} recipes are within 0.01 Dice of the best (development)")

# 6. best recipe (development only), result on every image
best = ranking[0]
channel, sigma, method, radius = best
print("Best recipe:", utils.recipe_name(best))
#test images: segmented only now, only with the chosen recipe
for d in test:
    d["result"] = {best: utils.segment(d["channels"], best)}
for d in data:
    m = utils.metrics(d["result"][best], d["mask"])
    d["dice"] = m["dice"]
    d["scores"] = [d["name"], f"{m['dice']:.3f}", f"{m['iou']:.3f}", f"{m['hd95']:.1f}"]
    title = f"Dice={m['dice']:.3f}  IoU={m['iou']:.3f}  HD95={m['hd95']:.1f} px"
    fig = utils.figure_row([d["image"]], [title], d["name"], d["mask"], [d["result"][best]])
    utils.save_figure(fig, F / "step6_final" / d["group"], d["name"])

# test: score table + best and worst case
fig = utils.figure_table([d["scores"] for d in test], "Test images - " + utils.recipe_name(best))
utils.save_figure(fig, F / "step6_final", "test_score_table")
for label, d in [("best", max(test, key=lambda d: d["dice"])), ("worst", min(test, key=lambda d: d["dice"]))]:
    fig = utils.figure_row([d["image"]], [f"Dice={d['dice']:.3f}"], f"{label} case: {d['name']}",
                           d["mask"], [d["result"][best]])
    utils.save_figure(fig, F / "step6_final", f"test_{label}_case")
for group in [development, test]:
    print(f"   {group[0]['group']}: mean Dice {np.mean([d['dice'] for d in group]):.3f}, "
          f"worst = {min(group, key=lambda d: d['dice'])['name']}")

# 7. The best recipe without the filter, then adding the clean-up steps one by one
names = ["no Gaussian filter", "Otsu threshold", "opening by reconstruction",
         "threshold only", "+ opening", "+ fill holes", "+ main object (chosen)"]
scores = {name: [] for name in names}
for d in development:
    mask = d["thresholded"][channel, sigma, method]
    scores["no Gaussian filter"].append(utils.dice(d["result"][channel, 0, method, radius], d["mask"]))
    scores["Otsu threshold"].append(utils.dice(d["result"][channel, sigma, "otsu", radius], d["mask"]))
    rebuilt = utils.clean_up(mask, radius, reconstruction=True)["main object"]
    scores["opening by reconstruction"].append(utils.dice(rebuilt, d["mask"]))
    for name, stage in zip(names[3:], utils.clean_up(mask, radius).values()):
        scores[name].append(utils.dice(stage, d["mask"]))
fig = utils.figure_bars(names, [np.mean(scores[n]) for n in names], "What each step brings (development)")
utils.save_figure(fig, F / "step7_ablation", "ablation")

# 8. Noise added to the test images: same recipe with each sigma
rng = np.random.default_rng(0)
curves = {f"sigma={s}": [] for s in config.SIGMAS}
examples, predictions = [], []
for level in config.NOISE_LEVELS:
    noisy_images = [utils.add_noise(d["image"], level, rng) for d in test]
    for s in config.SIGMAS:
        dices = []
        for d, noisy in zip(test, noisy_images):
            prediction = utils.segment(utils.extract_channels(noisy), (channel, s, method, radius))
            dices.append(utils.dice(prediction, d["mask"]))
            if d is test[0] and s == sigma:
                examples.append(noisy)
                predictions.append(prediction)
        curves[f"sigma={s}"].append(np.mean(dices))
fig = utils.figure_curves(config.NOISE_LEVELS, curves, "added noise (std)", "Sensitivity to noise (test)")
utils.save_figure(fig, F / "step8_noise", "dice_vs_noise")
fig = utils.figure_row(examples, [f"noise {l}" for l in config.NOISE_LEVELS], test[0]["name"],
                       test[0]["mask"], predictions)
utils.save_figure(fig, F / "step8_noise", "examples")

# 9. Manual mask grown or shrunk, as if another person had traced it
curves = {"automatic vs changed mask": [], "original vs changed mask": []}
for px in config.GT_CHANGES_PX:
    changed = [utils.change_mask(d["mask"], px) for d in test]
    curves["automatic vs changed mask"].append(np.mean([utils.dice(d["result"][best], c) for d, c in zip(test, changed)]))
    curves["original vs changed mask"].append(np.mean([utils.dice(d["mask"], c) for d, c in zip(test, changed)]))
fig = utils.figure_curves(config.GT_CHANGES_PX, curves, "mask change (pixels)", "Sensitivity to the manual mask (test)")
utils.save_figure(fig, F / "step9_manual_mask", "dice_vs_mask_change")
print("Done. Figures in", F)