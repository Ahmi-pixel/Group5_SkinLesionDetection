"""
train.py - trains the CNN: a 3-config ablation, then 3 seeds of the best config.

Ablation (seed 42, chosen by validation macro F1):
  A: plain cross-entropy, no augmentation
  B: + augmentation
  C: + augmentation + class-weighted cross-entropy (weight ~ 1/sqrt(class frequency))

The best config is then re-trained with seeds 7 and 2026, so we can report
mean +/- std over 3 seeds. Of those 3 runs, the one with the best val macro F1
is copied to outputs/models/best_model.pt.

Training details: AdamW (lr 2e-3, weight decay 1e-4), cosine learning-rate
schedule over 60 epochs, early stopping when val macro F1 has not improved
for 12 epochs. The test split is never used here.

Run: python -m src.train
"""

import json
import random
import shutil
import time

import numpy as np
import torch
import torch.nn as nn

from src import config as C
from src.data import get_data, class_counts
from src.metrics import compute_all
from src.model import SmallCNN, predict_logits


def set_seed(seed):
    """Fix every random number generator so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(labels):
    """Weight for each class = 1/sqrt(frequency), rescaled so the average weight is 1.

    sqrt makes the weighting gentler than 1/frequency: rare classes count more,
    but 'nv' is not ignored. (Plain 1/freq would weight 'df' ~58x more than 'nv'.)
    """
    freq = class_counts(labels) / len(labels)
    w = 1.0 / np.sqrt(freq)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate_loader(model, loader):
    """Return (labels, probabilities) for every sample in a loader."""
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.softmax(predict_logits(model, x), dim=1))   # logits -> probabilities
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def train_run(config_name, seed):
    """Train one model. Returns a summary dict and saves checkpoint + history."""
    cfg = C.CONFIGS[config_name]
    set_seed(seed)
    data = get_data(augment_train=cfg["augment"])
    tr_y = data["train"][1]

    # channels_last memory layout: measured ~1.3x faster convolutions on this CPU.
    model = SmallCNN().to(memory_format=torch.channels_last)
    weights = class_weights(tr_y) if cfg["class_weights"] else None
    criterion = nn.CrossEntropyLoss(weight=weights)          # weight=None -> plain CE
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    # Cosine schedule: lr glides from 2e-3 down to ~0 over MAX_EPOCHS epochs.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=C.MAX_EPOCHS)

    run_name = f"{config_name}_seed{seed}"
    ckpt_path = C.MODEL_DIR / f"cnn_{run_name}.pt"
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_macro_f1": [],
               "val_balanced_accuracy": [], "lr": []}
    best_f1, best_epoch, bad_epochs = -1.0, 0, 0
    t0 = time.time()

    for epoch in range(1, C.MAX_EPOCHS + 1):
        # ---- training pass ----
        model.train()                                        # dropout on, BatchNorm learns stats
        total, n = 0.0, 0
        for x, y in data["train_loader"]:
            x = x.contiguous(memory_format=torch.channels_last)  # match the model's layout
            optimizer.zero_grad()                            # clear old gradients
            loss = criterion(model(x), y)                    # forward pass + loss
            loss.backward()                                  # backpropagation
            optimizer.step()                                 # update weights
            total += loss.item() * len(y)
            n += len(y)
        scheduler.step()                                     # move lr along the cosine curve

        # ---- validation pass ----
        va_y, va_p = evaluate_loader(model, data["val_loader"])
        # Cross-entropy = mean of -log(probability of the true class), unweighted so
        # the val loss can be compared across configs.
        val_loss = float(nn.functional.nll_loss(torch.log(torch.tensor(va_p) + 1e-12),
                                                torch.tensor(va_y)))
        m = compute_all(va_y, va_p)
        history["epoch"].append(epoch)
        history["train_loss"].append(total / n)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(m["macro_f1"])
        history["val_balanced_accuracy"].append(m["balanced_accuracy"])
        history["lr"].append(optimizer.param_groups[0]["lr"])

        # ---- early stopping on val macro F1 ----
        if m["macro_f1"] > best_f1:
            best_f1, best_epoch, bad_epochs = m["macro_f1"], epoch, 0
            torch.save({"state_dict": model.state_dict(), "mean": data["mean"],
                        "std": data["std"], "config": config_name, "seed": seed,
                        "epoch": epoch, "val_macro_f1": best_f1}, ckpt_path)
        else:
            bad_epochs += 1
        print(f"[{run_name}] epoch {epoch:2d} train_loss {total/n:.3f} "
              f"val_f1 {m['macro_f1']:.4f} best {best_f1:.4f}@{best_epoch}")
        if bad_epochs >= C.PATIENCE:
            print(f"[{run_name}] early stop at epoch {epoch}")
            break

    # Re-score the best checkpoint on val so the summary matches the saved model.
    model.load_state_dict(torch.load(ckpt_path, weights_only=False)["state_dict"])
    va_y, va_p = evaluate_loader(model, data["val_loader"])
    val_metrics = compute_all(va_y, va_p)
    with open(C.METRIC_DIR / f"history_{run_name}.json", "w") as f:
        json.dump(history, f, indent=2)
    return {"run": run_name, "config": config_name, "seed": seed, "best_epoch": best_epoch,
            "epochs_run": epoch, "minutes": round((time.time() - t0) / 60, 2),
            "checkpoint": ckpt_path.name, "val": val_metrics}


def main():
    torch.set_num_threads(C.NUM_THREADS)
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    C.METRIC_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Ablation with seed 42.
    runs = [train_run(name, C.SEED) for name in C.CONFIGS]
    best_cfg = max(runs, key=lambda r: r["val"]["macro_f1"])["config"]
    print("Best config on val macro F1:", best_cfg)

    # 2) Two more seeds of the best config (seed 42 is already done).
    runs += [train_run(best_cfg, s) for s in C.SEEDS if s != C.SEED]

    # 3) Mean +/- std on val over the 3 seeds.
    seed_runs = [r for r in runs if r["config"] == best_cfg]
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc", "melanoma_recall"]
    seed_stats = {k: {"mean": float(np.mean([r["val"][k] for r in seed_runs])),
                      "std": float(np.std([r["val"][k] for r in seed_runs]))} for k in keys}

    # 4) Copy the best seed's checkpoint to best_model.pt for the app.
    best_run = max(seed_runs, key=lambda r: r["val"]["macro_f1"])
    shutil.copy(C.MODEL_DIR / best_run["checkpoint"], C.BEST_MODEL_PATH)

    summary = {"runs": runs, "best_config": best_cfg, "best_run": best_run["run"],
               "val_seed_stats": seed_stats,
               "total_minutes": round(sum(r["minutes"] for r in runs), 2)}
    with open(C.METRIC_DIR / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Best run {best_run['run']} saved to {C.BEST_MODEL_PATH}. "
          f"Total training time {summary['total_minutes']} min.")


if __name__ == "__main__":
    main()
