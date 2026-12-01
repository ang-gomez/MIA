"""
main.py - The full pipeline, from the images to the results (run after fft.py).
    1. Load images + manual masks          6. Best recipe on development -> test
    2. Colour channels                     7. Ablation: what each step brings
    3. Smoothing + threshold               8. Sensitivity to noise (test)
    4. Clean-up                            9. Sensitivity to the manual mask (test)
    5. Metrics for every recipe
Settings in config.py, functions in utils.py.
Figures in figures/, tables in results/.
"""

import numpy as np

import config
import utils


def run_step1():
    """Load + check every pair."""
    data = utils.load_data()
    for d in data:
        if d["image"].shape[:2] != d["mask"].shape or not d["mask"].any():
            raise ValueError(f"{d['name']}: mask with a wrong size or empty")
        fig = utils.figure_step1(d["image"], d["mask"], f"[{d['group']}] {d['name']}")
        utils.save_figure(fig, config.FIGURES_FOLDER / "step1_load", f"{d['group']}_{d['name']}")
    print(f"Step 1: {len(data)} images loaded")
    return data


def run_step2(data):
    """Channels of every image."""
    for d in data:
        d["channels"] = utils.extract_channels(d["image"])
        fig = utils.figure_step2(d["image"], d["mask"], d["channels"], f"[{d['group']}] {d['name']}")
        utils.save_figure(fig, config.FIGURES_FOLDER / "step2_channels", f"{d['group']}_{d['name']}")
    print(f"Step 2: {len(config.CHANNELS)} channels")


def run_step3(data):
    """Every channel x smoothing x threshold."""
    for d in data:
        d["thresholded"] = {}
        for channel in config.CHANNELS:
            for smoothing in config.SMOOTHINGS:
                for method in config.THRESHOLD_METHODS:
                    d["thresholded"][(channel, smoothing, method)] = utils.smooth_and_threshold(
                        d["channels"][channel], smoothing, method)
        fig = utils.figure_step3(d["thresholded"], d["mask"],
                                 f"[{d['group']}] {d['name']} - before clean-up")
        utils.save_figure(fig, config.FIGURES_FOLDER / "step3_threshold", f"{d['group']}_{d['name']}")
    print(f"Step 3: {len(data[0]['thresholded'])} thresholded masks per image")


def run_step4(data, recipes):
    """Clean-up of every recipe."""
    example = config.EXAMPLE_RECIPE
    for d in data:
        d["segmentations"] = {}
        for recipe in recipes:
            channel, smoothing, threshold, radius = recipe
            d["segmentations"][recipe] = utils.clean_up(
                d["thresholded"][(channel, smoothing, threshold)], radius)
        stages = utils.clean_up_stages(d["thresholded"][example[:3]], example[3])
        fig = utils.figure_step4(d["image"], stages, d["mask"],
                                 f"[{d['group']}] {d['name']} - {utils.recipe_name(example)}")
        utils.save_figure(fig, config.FIGURES_FOLDER / "step4_cleanup", f"{d['group']}_{d['name']}")
    print(f"Step 4: {len(recipes)} recipes")


def run_step5(data):
    """Dice / IoU / HD95 of every recipe on every image."""
    results = []
    for d in data:
        for recipe, prediction in d["segmentations"].items():
            channel, smoothing, threshold, radius = recipe
            row = {"image": d["name"], "group": d["group"], "recipe": utils.recipe_name(recipe),
                   "channel": channel, "smoothing": smoothing, "threshold": threshold,
                   "radius": radius}
            row.update(utils.compute_metrics(prediction, d["mask"]))
            results.append(row)
    utils.save_table(results, config.RESULTS_FOLDER / "step5_all_results.csv")

    folder = config.FIGURES_FOLDER / "step5_metrics"
    ranking = utils.mean_per_recipe(results, "development", config.RANKING_METRIC)
    utils.save_figure(utils.figure_all_recipes(ranking, "All recipes, sorted (development)"),
                      folder, "1_all_recipes_sorted")
    utils.save_figure(utils.figure_ranking(ranking, "20 best recipes (development)"),
                      folder, "2_top20_recipes")
    utils.save_figure(utils.figure_parameter_effects(results, "development", config.RANKING_METRIC),
                      folder, "3_effect_of_each_choice")
    print(f"Step 5: {len(results)} scores")
    return results


def run_step6(data, results):
    """Best recipe on development, result on test."""
    folder = config.FIGURES_FOLDER / "step6_final"
    metric = config.RANKING_METRIC

    # choose on development only: the test scores are never used here
    ranking = utils.mean_per_recipe(results, "development", metric)
    best = ranking[0][0]
    utils.save_table([{"rank": i + 1, "recipe": utils.recipe_name(r), f"development_{metric}": s}
                      for i, (r, s) in enumerate(ranking)],
                     config.RESULTS_FOLDER / "step6_ranking.csv")

    rows = []
    for d in data:
        scores = utils.compute_metrics(d["segmentations"][best], d["mask"])
        rows.append({"image": d["name"], "group": d["group"], **scores})
        fig = utils.figure_result(d["image"], d["mask"], d["segmentations"][best], scores,
                                  f"[{d['group']}] {d['name']}")
        utils.save_figure(fig, folder / d["group"], d["name"])
    utils.save_table(rows, config.RESULTS_FOLDER / "step6_best_recipe_scores.csv")

    test_rows = sorted([r for r in rows if r["group"] == "test"], key=lambda r: r[metric])
    utils.save_figure(utils.figure_score_table(test_rows, f"Test - {utils.recipe_name(best)}"),
                      folder, "test_score_table")
    for label, row in [("worst_case", test_rows[0]), ("best_case", test_rows[-1])]:
        d = next(d for d in data if d["name"] == row["image"])
        fig = utils.figure_result(d["image"], d["mask"], d["segmentations"][best], row,
                                  f"{label.replace('_', ' ')}: {d['name']}")
        utils.save_figure(fig, folder, f"test_{label}")

    print(f"Step 6: best recipe = {utils.recipe_name(best)}")
    print(f"        mean {metric}: development {ranking[0][1]:.3f}, "
          f"test {np.mean([r[metric] for r in test_rows]):.3f}")
    return best


def run_step7(data, best):
    """Remove or change one step of the best recipe at a time."""
    channel, smoothing, threshold, radius = best
    variants = {}   # name -> function(d) giving a mask

    def stage(name):
        return lambda d: utils.clean_up_stages(d["thresholded"][best[:3]], radius)[name]

    variants["threshold only"] = stage("threshold")
    variants["+ opening"] = stage("opening")
    variants["+ fill holes"] = stage("fill holes")
    variants["+ keep main object (= chosen recipe)"] = stage("main object")
    variants["opening by reconstruction instead"] = lambda d: utils.segment(
        d["channels"], best, opening_method="reconstruction")
    if smoothing != 0:
        variants["no smoothing"] = lambda d: d["segmentations"][(channel, 0, threshold, radius)]
    if threshold != "otsu":
        variants["Otsu instead"] = lambda d: d["segmentations"][(channel, smoothing, "otsu", radius)]

    rows = []
    for name, make_mask in variants.items():
        row = {"variant": name}
        for group in config.GROUPS:
            scores = [utils.compute_metrics(make_mask(d), d["mask"]) for d in data
                      if d["group"] == group]
            for metric in ["dice", "hd95"]:
                row[f"{group}_{metric}"] = float(np.nanmean([s[metric] for s in scores]))
        rows.append(row)
    utils.save_table(rows, config.RESULTS_FOLDER / "step7_ablation.csv")
    utils.save_figure(utils.figure_ablation(rows, "dice"),
                      config.FIGURES_FOLDER / "step7_ablation", "ablation")
    print(f"Step 7: {len(rows)} variants of the best recipe")


def run_step8(data, best):
    """Add noise to the test images, segment again."""
    test_data = [d for d in data if d["group"] == "test"]
    rng = np.random.default_rng(config.RANDOM_SEED)
    # same recipe with every smoothing: does smoothing help against noise?
    recipes = [best] + [(best[0], s, best[2], best[3]) for s in config.SMOOTHINGS if s != best[1]]
    scores = {r: {level: [] for level in config.NOISE_LEVELS} for r in recipes}
    examples = []

    for level in config.NOISE_LEVELS:
        for repeat in range(1 if level == 0 else config.NOISE_REPEATS):
            for d in test_data:
                noisy = utils.add_noise(d["image"], level, rng)
                channels = utils.extract_channels(noisy)
                for recipe in recipes:
                    prediction = utils.segment(channels, recipe)
                    scores[recipe][level].append(utils.dice(prediction, d["mask"]))
                    if d is test_data[0] and repeat == 0 and recipe == best:
                        examples.append((noisy, d["mask"], prediction, f"noise = {level}"))

    rows, curves = [], {}
    for recipe in recipes:
        means = [float(np.mean(scores[recipe][level])) for level in config.NOISE_LEVELS]
        label = ("chosen: " if recipe == best else "with ") + utils.smoothing_name(recipe[1])
        curves[label] = means
        rows += [{"recipe": utils.recipe_name(recipe), "noise_std": level, "mean_dice_test": m}
                 for level, m in zip(config.NOISE_LEVELS, means)]
    utils.save_table(rows, config.RESULTS_FOLDER / "step8_noise.csv")

    folder = config.FIGURES_FOLDER / "step8_noise"
    utils.save_figure(utils.figure_curves(config.NOISE_LEVELS, curves, "noise std",
                                          "mean Dice (test)", "Sensitivity to noise"),
                      folder, "dice_vs_noise")
    utils.save_figure(utils.figure_examples(*zip(*examples), test_data[0]["name"]),
                      folder, "examples")
    print(f"Step 8: {len(config.NOISE_LEVELS)} noise levels")


def run_step9(data, best):
    """Grow / shrink the manual masks of the test images."""
    test_data = [d for d in data if d["group"] == "test"]
    rows = []
    for pixels in config.GT_CHANGES_PX:
        changed = [utils.change_mask(d["mask"], pixels) for d in test_data]
        rows.append({"mask_change_px": pixels,
                     "dice_algorithm_vs_changed": float(np.mean(
                         [utils.dice(d["segmentations"][best], c) for d, c in zip(test_data, changed)])),
                     "dice_original_vs_changed": float(np.mean(
                         [utils.dice(d["mask"], c) for d, c in zip(test_data, changed)]))})
    utils.save_table(rows, config.RESULTS_FOLDER / "step9_ground_truth.csv")

    folder = config.FIGURES_FOLDER / "step9_ground_truth"
    curves = {"automatic vs changed manual mask": [r["dice_algorithm_vs_changed"] for r in rows],
              "original vs changed manual mask": [r["dice_original_vs_changed"] for r in rows]}
    utils.save_figure(utils.figure_curves(config.GT_CHANGES_PX, curves,
                                          "manual mask change (pixels)", "mean Dice (test)",
                                          "Sensitivity to the manual mask"),
                      folder, "dice_vs_mask_change")

    d = test_data[0]
    shown = [min(config.GT_CHANGES_PX), 0, max(config.GT_CHANGES_PX)]
    fig = utils.figure_examples([d["image"]] * 3, [utils.change_mask(d["mask"], p) for p in shown],
                                [d["segmentations"][best]] * 3,
                                [f"mask change = {p:+d} px" for p in shown],
                                f"{d['name']} - green = changed manual mask, red = automatic")
    utils.save_figure(fig, folder, "examples")
    print(f"Step 9: {len(config.GT_CHANGES_PX)} mask changes")


def main():
    data = run_step1()
    run_step2(data)
    run_step3(data)
    run_step4(data, utils.all_recipes())
    results = run_step5(data)
    best = run_step6(data, results)
    run_step7(data, best)
    run_step8(data, best)
    run_step9(data, best)
    print(f"\nDone. Figures in {config.FIGURES_FOLDER}, tables in {config.RESULTS_FOLDER}")


if __name__ == "__main__":
    main()