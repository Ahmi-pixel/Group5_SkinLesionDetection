"""
evaluate.py - the ONE place the test split is used: final evaluation and figures.

What it does:
  1. Scores every baseline (models chosen on val by baseline.py) on test.
  2. Scores the CNN ablation runs A/B/C (seed 42) on test.
  3. Scores the best config's 3 seeds with 8-way test-time augmentation (TTA):
     the logits of the 4 rotations x 2 flips are averaged. Reports mean +/- std.
  4. Temperature scaling: finds T on VAL so that softmax(logits / T) is better
     calibrated; reports ECE before and after on test.
  5. Chooses a confidence threshold on VAL (lowest threshold whose kept val
     predictions reach 90% accuracy); below it the app says "UNCERTAIN".
  6. Writes outputs/metrics/*.json, results_table.csv and every figure.
  7. Saves 6 example test images to examples/ for the Gradio demo.

Run: python -m src.evaluate   (after src.baseline and src.train)
"""

import json

import joblib
import matplotlib
matplotlib.use("Agg")                          # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_curve, auc as auc_fn

from src import config as C
from src.baseline import BASELINE_PATH, extract_features, raw_pixels
from src.data import get_data, class_counts
from src.gradcam import GradCAM, overlay
from src.metrics import (compute_all, normalised_confusion, reliability_bins,
                         expected_calibration_error, malignant_prob, is_malignant, TABLE_KEYS)
from src.model import load_checkpoint, predict_logits

# Colours: a validated categorical palette (blue, orange, aqua) + neutral greys.
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
# Liberation Sans has the same letter widths as Arial, the font used on the slides, so
# figure text matches the slide text. savefig.dpi 300 keeps figures sharp when projected.
plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
                     "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def normalised_tensor(images, mean, std):
    """uint8 (N, 28, 28, 3) -> normalised float tensor (N, 3, 28, 28)."""
    x = torch.from_numpy(images).float().permute(0, 3, 1, 2) / 255.0
    return (x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)


def cnn_logits(ckpt_path, images, tta):
    """Logits of a saved CNN on raw uint8 images (uses the checkpoint's train mean/std)."""
    model, ck = load_checkpoint(ckpt_path)
    return predict_logits(model, normalised_tensor(images, ck["mean"], ck["std"]), tta=tta).numpy()


def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)       # subtract max for numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits, y):
    """Grid-search the T in [0.5, 5] that minimises negative log-likelihood on val."""
    grid = np.round(np.arange(0.5, 5.0001, 0.01), 2)
    nll = [-np.log(softmax(logits, T)[np.arange(len(y)), y] + 1e-12).mean() for T in grid]
    return float(grid[int(np.argmin(nll))])


def choose_threshold(probs, y, target=C.TARGET_SELECTIVE_ACC):
    """Lowest confidence threshold whose kept predictions reach `target` accuracy on val."""
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        keep = conf >= t
        if keep.sum() > 0 and correct[keep].mean() >= target:
            return float(t)
    return 0.99


def selective_curve(probs, y):
    """Coverage and accuracy of kept predictions for thresholds 0..0.99."""
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y
    ts = np.round(np.arange(0.0, 1.0, 0.01), 2)
    cov = np.array([(conf >= t).mean() for t in ts])
    acc = np.array([correct[conf >= t].mean() if (conf >= t).any() else np.nan for t in ts])
    return ts, cov, acc


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIGURE_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print("  wrote figures/" + name)


def dump(obj, name):
    with open(C.METRIC_DIR / name, "w") as f:
        json.dump(obj, f, indent=2)
    print("  wrote metrics/" + name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    torch.set_num_threads(C.NUM_THREADS)
    C.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    C.EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    data = get_data()
    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = data["train"], data["val"], data["test"]
    summary = json.load(open(C.METRIC_DIR / "train_summary.json"))
    best_cfg = summary["best_config"]

    rows, all_metrics = [], {}

    def add(name, probs, group):
        m = compute_all(te_y, probs)
        all_metrics[name] = m
        rows.append({"model": name, "group": group, **{k: m[k] for k in TABLE_KEYS}})
        return m

    # ---- 1. Baselines on test ----
    print("Baselines ...")
    baselines = joblib.load(BASELINE_PATH)
    te_feat, te_pix = extract_features(te_x), raw_pixels(te_x)
    for name, b in baselines.items():
        X = te_feat if b["input"] == "features" else te_pix
        add(name, b["model"].predict_proba(X), "baseline")

    # ---- 2. CNN ablation A/B/C (seed 42, single view) ----
    print("CNN ablation ...")
    for cfg in C.CONFIGS:
        logits = cnn_logits(C.MODEL_DIR / f"cnn_{cfg}_seed{C.SEED}.pt", te_x, tta=False)
        add(f"CNN-{cfg} (seed {C.SEED})", softmax(logits), "cnn_ablation")

    # ---- 3. Best config, 3 seeds, with TTA ----
    print("Seeds with TTA ...")
    seed_metrics = []
    for s in C.SEEDS:
        logits = cnn_logits(C.MODEL_DIR / f"cnn_{best_cfg}_seed{s}.pt", te_x, tta=True)
        m = compute_all(te_y, softmax(logits))
        all_metrics[f"CNN-{best_cfg} + TTA (seed {s})"] = m
        seed_metrics.append(m)
    mean_row = {k: float(np.mean([m[k] for m in seed_metrics])) for k in TABLE_KEYS}
    std_row = {k: float(np.std([m[k] for m in seed_metrics])) for k in TABLE_KEYS}
    rows.append({"model": f"CNN-{best_cfg} + TTA, mean of 3 seeds", "group": "cnn_seeds", **mean_row})
    rows.append({"model": f"CNN-{best_cfg} + TTA, std of 3 seeds", "group": "cnn_seeds", **std_row})
    dump({"config": best_cfg, "seeds": C.SEEDS, "per_seed": seed_metrics,
          "mean": mean_row, "std": std_row}, "seed_stats_test.json")

    # ---- 4. Final model: best seed + TTA + temperature scaling ----
    print("Final model, temperature scaling ...")
    best_seed = int(summary["best_run"].split("seed")[1])
    va_logits = cnn_logits(C.BEST_MODEL_PATH, va_x, tta=True)
    te_logits = cnn_logits(C.BEST_MODEL_PATH, te_x, tta=True)
    T = fit_temperature(va_logits, va_y)
    te_p_raw, te_p = softmax(te_logits), softmax(te_logits, T)
    va_p = softmax(va_logits, T)
    final_name = f"Final: CNN-{best_cfg} seed {best_seed} + TTA + temp. scaling"
    final = add(final_name, te_p, "final")
    calib = {"temperature": T,
             "val_ece_before": expected_calibration_error(va_y, softmax(va_logits)),
             "val_ece_after": expected_calibration_error(va_y, va_p),
             "test_ece_before": expected_calibration_error(te_y, te_p_raw),
             "test_ece_after": expected_calibration_error(te_y, te_p)}
    dump(calib, "calibration.json")

    # ---- 5. Confidence threshold chosen on val ----
    thr = choose_threshold(va_p, va_y)
    keep_va, keep_te = va_p.max(1) >= thr, te_p.max(1) >= thr
    selective = {
        "threshold": thr, "target_val_accuracy": C.TARGET_SELECTIVE_ACC,
        "val_coverage": float(keep_va.mean()),
        "val_selective_accuracy": float((va_p.argmax(1) == va_y)[keep_va].mean()),
        "test_coverage": float(keep_te.mean()),
        "test_selective_accuracy": float((te_p.argmax(1) == te_y)[keep_te].mean()),
        "test_full_accuracy": float((te_p.argmax(1) == te_y).mean()),
        # Of the real malignant test cases, how many land in the 'UNCERTAIN' bucket?
        "test_malignant_flagged_uncertain": float((~keep_te)[is_malignant(te_y)].mean()),
    }
    dump(selective, "selective_prediction.json")
    ck = torch.load(C.BEST_MODEL_PATH, weights_only=False)
    dump({"model": C.BEST_MODEL_PATH.name, "config": best_cfg, "seed": best_seed,
          "temperature": T, "confidence_threshold": thr, "tta": True,
          "mean": ck["mean"], "std": ck["std"]}, "deployment.json")

    # ---- 6. Benchmark comparison (MedMNIST v2 paper) ----
    bench = {"published": C.BENCHMARK,
             "ours_final": {"auc": final["macro_auc"], "acc": final["accuracy"]},
             "ours_3seed_mean": {"auc": mean_row["macro_auc"], "acc": mean_row["accuracy"]},
             "source": "Yang et al. (2023), MedMNIST v2, Scientific Data 10:41, Table 4"}
    dump(bench, "benchmark_comparison.json")

    # ---- 7. Tables ----
    dump(all_metrics, "test_metrics.json")
    table = pd.DataFrame(rows)
    # Round once, to the 3 decimals used in the README, slides and report. (Rounding to 4 and
    # then displaying 3 would round twice and could be off by 0.001.)
    table[TABLE_KEYS] = table[TABLE_KEYS].round(3)
    table.to_csv(C.METRIC_DIR / "results_table.csv", index=False)
    print("  wrote metrics/results_table.csv")
    print(table.to_string(index=False))

    # ---- 8. Figures ----
    print("Figures ...")
    x = np.arange(C.NUM_CLASSES)

    # 8a. Class distribution (grouped bars, one colour per split)
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for i, (split, ys, col) in enumerate([("train", tr_y, BLUE), ("val", va_y, ORANGE),
                                          ("test", te_y, AQUA)]):
        counts = class_counts(ys)
        bars = ax.bar(x + (i - 1) * 0.27, counts, 0.25, color=col, label=f"{split} (n={len(ys)})")
        if split == "train":
            ax.bar_label(bars, labels=[f"{c/len(ys):.1%}" for c in counts], fontsize=10, padding=2)
    ax.set_xticks(x, C.CLASS_NAMES)
    ax.set_ylabel("Number of images")
    ax.set_title("DermaMNIST class distribution (labels show train %)")
    ax.legend(frameon=False)
    save(fig, "class_distribution.png")

    # 8b. Training curves for the ablation (seed 42)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for cfg, col in zip(C.CONFIGS, [BLUE, ORANGE, AQUA]):
        h = json.load(open(C.METRIC_DIR / f"history_{cfg}_seed{C.SEED}.json"))
        axes[0].plot(h["epoch"], h["train_loss"], color=col, lw=2, label=f"{cfg} train")
        axes[0].plot(h["epoch"], h["val_loss"], color=col, lw=2, ls="--", label=f"{cfg} val")
        axes[1].plot(h["epoch"], h["val_macro_f1"], color=col, lw=2, label=f"Config {cfg}")
        best = int(np.argmax(h["val_macro_f1"]))
        axes[1].plot(h["epoch"][best], h["val_macro_f1"][best], "o", color=col, ms=6)
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Loss (solid train, dashed val)")
    axes[1].set(xlabel="Epoch", ylabel="Val macro F1", title="Val macro F1 (dot = best epoch)")
    axes[0].legend(frameon=False, fontsize=9, ncol=3)
    axes[1].legend(frameon=False)
    save(fig, "training_curves.png")

    # 8c. Normalised confusion matrix (final model)
    cm = normalised_confusion(te_y, te_p)
    fig, ax = plt.subplots(figsize=(4.8, 4.3))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(C.NUM_CLASSES):
        for j in range(C.NUM_CLASSES):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=9.5,
                    color="white" if cm[i, j] > 0.5 else "#191919")
    ax.set_xticks(x, C.CLASS_NAMES)
    ax.set_yticks(x, C.CLASS_NAMES)
    ax.set(xlabel="Predicted", ylabel="True", title="Normalised confusion matrix (test)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, "confusion_matrix.png")

    # 8d. Per-class recall: best baseline (by val macro F1) vs final CNN
    bval = json.load(open(C.METRIC_DIR / "baselines_val.json"))["grid"]
    best_base = max((g for g in bval if g["model"] != "Majority class"),
                    key=lambda g: g["val_macro_f1"])["model"]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    for off, name, col, lab in [(-0.2, best_base, BLUE, f"Best baseline: {best_base}"),
                                (0.2, final_name, ORANGE, "Final CNN")]:
        bars = ax.bar(x + off, all_metrics[name]["per_class_recall"], 0.38, color=col, label=lab)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=1)
    ax.set_xticks(x, C.CLASS_NAMES)
    ax.set(ylabel="Recall (test)", ylim=(0, 1.1), title="Per-class recall")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "per_class_recall.png")

    # 8e. ROC curves: one panel per class (one-vs-rest) + malignant vs benign
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), sharex=True, sharey=True)
    for k, ax in enumerate(axes.flat):
        if k < C.NUM_CLASSES:
            yk, pk, title = (te_y == k).astype(int), te_p[:, k], C.CLASS_NAMES[k]
        else:
            yk, pk, title = is_malignant(te_y).astype(int), malignant_prob(te_p), "malignant vs benign"
        fpr, tpr, _ = roc_curve(yk, pk)
        ax.plot(fpr, tpr, color=BLUE if k < C.NUM_CLASSES else ORANGE, lw=2)
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls=":")
        ax.set_title(f"{title}  AUC={auc_fn(fpr, tpr):.3f}", fontsize=11)
    for ax in axes[1]:
        ax.set_xlabel("False positive rate")
    for ax in axes[:, 0]:
        ax.set_ylabel("True positive rate")
    fig.suptitle("ROC curves, final model (test)")
    save(fig, "roc_curves.png")

    # 8f. Reliability diagram before / after temperature scaling
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=":", label="Perfect calibration")
    for p, col, lab in [(te_p_raw, BLUE, f"Before (ECE={calib['test_ece_before']:.3f})"),
                        (te_p, ORANGE, f"After T={T:.2f} (ECE={calib['test_ece_after']:.3f})")]:
        b = np.array(reliability_bins(te_y, p))
        ax.plot(b[:, 0], b[:, 1], "o-", color=col, lw=2, ms=5, label=lab)
    ax.set(xlabel="Confidence", ylabel="Accuracy", xlim=(0, 1), ylim=(0, 1),
           title="Reliability diagram (test)")
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    save(fig, "reliability_diagram.png")

    # 8g. Coverage vs accuracy as the confidence threshold rises
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for p, yy, col, lab in [(va_p, va_y, BLUE, "val"), (te_p, te_y, ORANGE, "test")]:
        _, cov, acc = selective_curve(p, yy)
        ax.plot(cov, acc, color=col, lw=2, label=lab)
    ax.plot(selective["test_coverage"], selective["test_selective_accuracy"], "o", color=ORANGE, ms=8)
    ax.annotate(f"threshold {thr:.2f} (chosen on val)\ntest: coverage {selective['test_coverage']:.0%},"
                f" accuracy {selective['test_selective_accuracy']:.1%}",
                (selective["test_coverage"], selective["test_selective_accuracy"]),
                xytext=(0.05, 0.08), textcoords="axes fraction", fontsize=10,
                arrowprops={"arrowstyle": "-", "color": GREY})
    ax.set(xlabel="Coverage (fraction of images the model answers)",
           ylabel="Accuracy on answered images", title="Coverage vs accuracy")
    ax.legend(frameon=False)
    save(fig, "coverage_accuracy.png")

    # 8h. Grad-CAM grid: 8 correct and 8 wrong test images
    model, _ = load_checkpoint(C.BEST_MODEL_PATH)
    cam = GradCAM(model)
    te_t = normalised_tensor(te_x, ck["mean"], ck["std"])
    pred = te_p.argmax(1)
    rng = np.random.default_rng(C.SEED)
    # Correct: one or two per class so the grid shows variety. Wrong: random.
    correct_idx = []
    for k in [4, 1, 0, 2, 5, 6, 3, 4]:
        cands = np.where((pred == te_y) & (te_y == k))[0]
        cands = np.setdiff1d(cands, correct_idx)
        if len(cands):
            correct_idx.append(int(rng.choice(cands)))
    wrong_idx = rng.choice(np.where(pred != te_y)[0], 8, replace=False).tolist()
    fig, axes = plt.subplots(4, 8, figsize=(14, 8))
    for a in axes.flat:
        a.axis("off")                                   # hide axes (and any unused panel)
    for row, (idxs, tag) in enumerate([(correct_idx, "correct"), (wrong_idx, "wrong")]):
        for j, i in enumerate(idxs[:8]):
            heat, _ = cam(te_t[i:i + 1], class_idx=int(pred[i]))
            a_img, a_cam = axes[row * 2, j], axes[row * 2 + 1, j]
            # Smooth (bicubic) upscaling for display only; the model still sees 28x28.
            a_img.imshow(Image.fromarray(te_x[i]).resize((224, 224), Image.BICUBIC))
            a_cam.imshow(overlay(te_x[i], heat, size=224))
            a_img.set_title(f"true {C.CLASS_NAMES[te_y[i]]}\npred {C.CLASS_NAMES[pred[i]]}"
                            f" ({te_p[i].max():.2f})", fontsize=10,
                            color="#191919" if tag == "correct" else "#c0392b")
        axes[row * 2, 0].text(-0.35, 0.5, tag.upper(), transform=axes[row * 2, 0].transAxes,
                              rotation=90, va="center", fontsize=12, weight="bold")
    fig.suptitle("Grad-CAM on the last conv block (top row: image, bottom row: heatmap)")
    save(fig, "gradcam_grid.png")

    gradcam_slide_figure(model, te_x, te_y, te_t, te_p)    # compact version for the slides

    # ---- 9. Example images for the demo (one per class, 6 classes, from test) ----
    for k in [4, 1, 0, 2, 5, 6]:
        cands = np.where(te_y == k)[0]
        i = int(cands[np.argmax(te_p[cands, k])])           # a clear example of the class
        # Nearest-neighbour upscale x8 so the file is viewable; the app's box
        # downscale back to 28x28 recovers the original pixels exactly.
        Image.fromarray(te_x[i]).resize((224, 224), Image.NEAREST).save(
            C.EXAMPLES_DIR / f"{C.CLASS_NAMES[k]}_test{i}.png")
    print("  wrote 6 example images to examples/")


def gradcam_slide_figure(model, te_x, te_y, te_t, te_p):
    """A compact Grad-CAM figure with large labels for the slides:
    4 correct and 4 wrong test predictions, each shown as image + heatmap."""
    cam = GradCAM(model)
    pred = te_p.argmax(1)
    rng = np.random.default_rng(C.SEED)
    correct = [int(rng.choice(np.where((pred == te_y) & (te_y == k))[0])) for k in [4, 1, 0, 5]]
    wrong = rng.choice(np.where(pred != te_y)[0], 4, replace=False).tolist()
    fig, axes = plt.subplots(2, 8, figsize=(10, 3.5))
    for a in axes.flat:
        a.axis("off")
    for row, idxs in enumerate([correct, wrong]):
        for j, i in enumerate(idxs):
            heat, _ = cam(te_t[i:i + 1], class_idx=int(pred[i]))
            axes[row, 2 * j].imshow(Image.fromarray(te_x[i]).resize((224, 224), Image.BICUBIC))
            axes[row, 2 * j + 1].imshow(overlay(te_x[i], heat, size=224))
            axes[row, 2 * j].set_title(f"true {C.CLASS_NAMES[te_y[i]]} \u2192 pred {C.CLASS_NAMES[pred[i]]}"
                                       f" ({te_p[i].max():.2f})", fontsize=12, loc="left",
                                       color="#191919" if row == 0 else "#c0392b")
        axes[row, 0].text(-0.12, 0.5, ["CORRECT", "WRONG"][row], transform=axes[row, 0].transAxes,
                          rotation=90, va="center", ha="right", fontsize=12, weight="bold")
    save(fig, "gradcam_slide.png")


if __name__ == "__main__":
    main()
