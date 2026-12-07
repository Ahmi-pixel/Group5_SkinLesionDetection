"""
data.py - loading DermaMNIST, normalising it and augmenting it.

Main ideas:
  * We use the OFFICIAL MedMNIST split: train 7007 / val 1003 / test 2005.
  * Mean and standard deviation for normalisation are computed on the TRAIN
    split only. Using val or test statistics would leak information.
  * Augmentation (random flips, 90-degree rotations, small brightness and
    contrast changes) is applied to training images only. Skin lesions have
    no "up" direction, so flipped or rotated lesions are still realistic.
"""

import numpy as np                         # array maths
import torch                               # tensors
from torch.utils.data import Dataset, DataLoader  # PyTorch data pipeline helpers
from medmnist import DermaMNIST            # official MedMNIST loader (downloads the .npz)

from src import config as C                # our settings


def load_split(split):
    """Return (images, labels) for 'train', 'val' or 'test' as numpy arrays.

    images: uint8 array of shape (N, 28, 28, 3), values 0..255
    labels: int64 array of shape (N,), values 0..6
    """
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)          # make data/ if missing
    ds = DermaMNIST(split=split, download=True, root=str(C.DATA_DIR), size=C.IMG_SIZE)
    images = ds.imgs                                        # (N, 28, 28, 3) uint8
    labels = ds.labels.reshape(-1).astype(np.int64)         # (N, 1) -> (N,)
    return images, labels


def compute_mean_std(train_images):
    """Per-channel mean and std of the TRAIN images, on the 0..1 scale."""
    x = train_images.astype(np.float32) / 255.0             # scale to 0..1
    mean = x.mean(axis=(0, 1, 2))                           # average over N, H, W -> 3 numbers
    std = x.std(axis=(0, 1, 2))                             # same for std
    return mean.tolist(), std.tolist()                      # plain lists save to JSON easily


def to_tensor(images):
    """uint8 (N, H, W, 3) numpy -> float tensor (N, 3, H, W) in 0..1."""
    t = torch.from_numpy(images).float() / 255.0            # to float 0..1
    return t.permute(0, 3, 1, 2).contiguous()               # channels-first for PyTorch


def augment(img):
    """Randomly augment ONE image tensor of shape (3, H, W) in 0..1."""
    if torch.rand(1).item() < 0.5:                          # 50%: horizontal flip
        img = torch.flip(img, dims=[2])
    if torch.rand(1).item() < 0.5:                          # 50%: vertical flip
        img = torch.flip(img, dims=[1])
    k = int(torch.randint(0, 4, (1,)).item())               # 0, 1, 2 or 3 quarter turns
    img = torch.rot90(img, k, dims=[1, 2])                  # rotate by k * 90 degrees
    # Brightness: add the same small random number to every pixel.
    b = (torch.rand(1).item() * 2 - 1) * C.BRIGHTNESS_JITTER
    # Contrast: stretch or shrink pixel values around the image mean.
    c = 1.0 + (torch.rand(1).item() * 2 - 1) * C.CONTRAST_JITTER
    m = img.mean()                                          # image mean brightness
    img = (img - m) * c + m + b                             # apply contrast then brightness
    return img.clamp(0.0, 1.0)                              # keep values valid


class DermaDataset(Dataset):
    """A PyTorch Dataset that returns (normalised image, label) pairs."""

    def __init__(self, images, labels, mean, std, augment_on=False):
        self.x = to_tensor(images)                          # all images as one tensor (small: ~16 MB)
        self.y = torch.from_numpy(labels)                   # labels tensor
        self.mean = torch.tensor(mean).view(3, 1, 1)        # shape (3,1,1) broadcasts over H, W
        self.std = torch.tensor(std).view(3, 1, 1)
        self.augment_on = augment_on                        # only True for training

    def __len__(self):
        return len(self.y)                                  # number of samples

    def __getitem__(self, i):
        img = self.x[i]                                     # (3, 28, 28) in 0..1
        if self.augment_on:
            img = augment(img)                              # random changes, train only
        img = (img - self.mean) / self.std                  # normalise with TRAIN stats
        return img, self.y[i]


def get_data(augment_train=False):
    """Load all three splits and build DataLoaders.

    Returns a dict with loaders, raw arrays and the train mean/std.
    """
    tr_x, tr_y = load_split("train")
    va_x, va_y = load_split("val")
    te_x, te_y = load_split("test")
    mean, std = compute_mean_std(tr_x)                      # TRAIN ONLY statistics

    train_ds = DermaDataset(tr_x, tr_y, mean, std, augment_on=augment_train)
    val_ds = DermaDataset(va_x, va_y, mean, std)            # never augmented
    test_ds = DermaDataset(te_x, te_y, mean, std)           # never augmented

    return {
        # shuffle=True so each epoch sees the training images in a new order
        "train_loader": DataLoader(train_ds, batch_size=C.BATCH_SIZE, shuffle=True),
        "val_loader": DataLoader(val_ds, batch_size=512, shuffle=False),
        "test_loader": DataLoader(test_ds, batch_size=512, shuffle=False),
        "train": (tr_x, tr_y), "val": (va_x, va_y), "test": (te_x, te_y),
        "mean": mean, "std": std,
    }


def class_counts(labels):
    """How many samples of each of the 7 classes."""
    return np.bincount(labels, minlength=C.NUM_CLASSES)


if __name__ == "__main__":
    # Quick sanity check: python -m src.data
    d = get_data()
    for s in ["train", "val", "test"]:
        print(s, d[s][0].shape, dict(zip(C.CLASS_NAMES, class_counts(d[s][1]).tolist())))
    print("train mean", d["mean"], "std", d["std"])
