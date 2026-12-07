"""
baseline.py - classical machine-learning baselines (no deep learning).

Baselines show whether the CNN is actually worth it. We train:
  1. Majority class      - always predicts the most common class ('nv').
  2. Logistic regression - on raw pixels (2352 numbers), class_weight='balanced'.
  3. Random forest       - on hand-crafted features (see extract_features).
  4. RBF SVM             - on the same hand-crafted features.

Hyperparameters are chosen by macro F1 on the VALIDATION split. The test split
is NOT touched here. evaluate.py loads the saved models and scores them on test
once, at the very end.

Run: python -m src.baseline
"""

import json
import time
import warnings

import joblib                                        # save/load scikit-learn models
import numpy as np
from skimage.color import rgb2hsv, rgb2gray           # colour space conversions
from skimage.feature import local_binary_pattern, hog  # texture and shape features
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline            # chain scaler + model
from sklearn.preprocessing import StandardScaler      # zero mean, unit variance
from sklearn.svm import SVC

from src import config as C
from src.data import load_split
from src.metrics import compute_all

BASELINE_PATH = C.MODEL_DIR / "baselines.joblib"     # where the chosen models are saved


def extract_features(images):
    """Turn each 28x28 RGB image into a 388-number hand-crafted feature vector.

    - HSV colour histograms (16 bins x 3 channels = 48): lesion colour
    - RGB mean and std (6): overall colour and colour spread
    - LBP texture histogram (10): local texture patterns (smooth vs rough)
    - HOG (324): edge directions, roughly the lesion's shape and border
    """
    feats = []
    for img in images:                                   # img: (28, 28, 3) uint8
        rgb = img.astype(np.float32) / 255.0             # 0..1 floats
        hsv = rgb2hsv(rgb)                               # hue, saturation, value
        hsv_hist = [np.histogram(hsv[..., c], bins=16, range=(0, 1), density=False)[0]
                    for c in range(3)]
        hsv_hist = np.concatenate(hsv_hist) / (28 * 28)  # normalise counts to fractions
        rgb_stats = np.concatenate([rgb.mean(axis=(0, 1)), rgb.std(axis=(0, 1))])
        gray = rgb2gray(rgb)                             # one channel for texture/shape
        gray_u8 = (gray * 255).astype(np.uint8)          # LBP expects integer images
        # 'uniform' LBP with 8 neighbours gives codes 0..9 (10 patterns)
        lbp = local_binary_pattern(gray_u8, P=8, R=1, method="uniform")
        lbp_hist = np.histogram(lbp, bins=10, range=(0, 10))[0] / (28 * 28)
        # HOG: 7x7-pixel cells, 2x2-cell blocks -> 3*3 blocks * 4 cells * 9 orientations
        hog_f = hog(gray, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2))
        feats.append(np.concatenate([hsv_hist, rgb_stats, lbp_hist, hog_f]))
    return np.array(feats, dtype=np.float32)


def raw_pixels(images):
    """Flatten 28x28x3 images into 2352-long vectors scaled to 0..1."""
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


def select(name, candidates, Xtr, ytr, Xva, yva, log):
    """Fit every candidate model, keep the one with the best val macro F1."""
    best, best_f1 = None, -1.0
    for params, model in candidates:
        t0 = time.time()
        model.fit(Xtr, ytr)                              # train on TRAIN only
        m = compute_all(yva, model.predict_proba(Xva))   # score on VAL
        log.append({"model": name, "params": params, "val_macro_f1": m["macro_f1"],
                    "val_balanced_accuracy": m["balanced_accuracy"],
                    "seconds": round(time.time() - t0, 1)})
        print(f"  {name} {params}: val macro F1 = {m['macro_f1']:.4f} ({time.time()-t0:.0f}s)")
        if m["macro_f1"] > best_f1:
            best, best_f1 = (params, model), m["macro_f1"]
    return best


def main():
    np.random.seed(C.SEED)
    # scikit-learn 1.9 warns that SVC(probability=True) will change in a future
    # version; it still works in our pinned version, so we hide that notice.
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    C.METRIC_DIR.mkdir(parents=True, exist_ok=True)

    tr_x, tr_y = load_split("train")
    va_x, va_y = load_split("val")

    print("Extracting hand-crafted features ...")
    Ftr, Fva = extract_features(tr_x), extract_features(va_x)
    Ptr, Pva = raw_pixels(tr_x), raw_pixels(va_x)

    log, chosen = [], {}

    # 1. Majority class. strategy="prior" predicts 'nv' but outputs class
    #    frequencies as probabilities (so AUC can be computed; it will be 0.5).
    print("Majority class")
    chosen["Majority class"] = select("Majority class",
        [({}, DummyClassifier(strategy="prior"))], Ptr, tr_y, Pva, va_y, log)

    # 2. Logistic regression on raw pixels. C = inverse regularisation strength.
    print("Logistic regression (raw pixels)")
    chosen["LogReg (pixels)"] = select("LogReg (pixels)", [
        ({"C": c}, make_pipeline(StandardScaler(),
            LogisticRegression(C=c, class_weight="balanced", max_iter=2000)))
        for c in [0.0001, 0.001, 0.01]], Ptr, tr_y, Pva, va_y, log)

    # 3. Random forest on hand-crafted features.
    print("Random forest (features)")
    chosen["Random forest (features)"] = select("Random forest (features)", [
        ({"max_depth": d, "class_weight": cw},
         RandomForestClassifier(n_estimators=300, max_depth=d, class_weight=cw,
                                n_jobs=-1, random_state=C.SEED))
        for d in [10, 20, None] for cw in [None, "balanced_subsample"]],
        Ftr, tr_y, Fva, va_y, log)

    # 4. RBF-kernel SVM on standardised hand-crafted features.
    print("RBF SVM (features)")
    chosen["RBF SVM (features)"] = select("RBF SVM (features)", [
        ({"C": c, "class_weight": cw},
         make_pipeline(StandardScaler(), SVC(kernel="rbf", C=c, gamma="scale",
                       class_weight=cw, probability=True, random_state=C.SEED)))
        for c in [1, 10] for cw in [None, "balanced"]], Ftr, tr_y, Fva, va_y, log)

    # Save the chosen models (+ which input each one needs) for evaluate.py.
    to_save = {}
    for name, (params, model) in chosen.items():
        feature_type = "features" if "features" in name else "pixels"
        to_save[name] = {"model": model, "params": params, "input": feature_type}
    joblib.dump(to_save, BASELINE_PATH, compress=3)

    summary = {"grid": log,
               "chosen": {n: v["params"] for n, v in to_save.items()}}
    with open(C.METRIC_DIR / "baselines_val.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Chosen hyperparameters:", summary["chosen"])


if __name__ == "__main__":
    main()
