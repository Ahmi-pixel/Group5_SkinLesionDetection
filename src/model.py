"""
model.py - a small CNN trained from scratch on 28x28 images.

Architecture (input 3 x 28 x 28):
  Block 1: [3x3 conv -> BatchNorm -> ReLU] x2, 32 channels  -> MaxPool -> 32 x 14 x 14
  Block 2: [3x3 conv -> BatchNorm -> ReLU] x2, 64 channels  -> MaxPool -> 64 x 7 x 7
  Block 3: [3x3 conv -> BatchNorm -> ReLU] x2, 128 channels               -> 128 x 7 x 7
  Global average pooling -> 128 numbers -> Dropout(0.3) -> Linear -> 7 class scores

About 290k parameters, small enough to train on a laptop CPU in minutes.
"""

import torch
import torch.nn as nn

from src import config as C


def conv_bn_relu(in_ch, out_ch):
    """3x3 convolution + batch normalisation + ReLU.

    padding=1 keeps the height and width the same. bias=False because
    BatchNorm has its own shift (beta), so a conv bias would be redundant.
    """
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),          # normalise activations -> faster, stabler training
        nn.ReLU(inplace=True),           # non-linearity: max(0, x)
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes=C.NUM_CLASSES, dropout=C.DROPOUT):
        super().__init__()
        # Each block = two conv layers with the same number of channels.
        self.block1 = nn.Sequential(conv_bn_relu(3, 32), conv_bn_relu(32, 32))
        self.block2 = nn.Sequential(conv_bn_relu(32, 64), conv_bn_relu(64, 64))
        self.block3 = nn.Sequential(conv_bn_relu(64, 128), conv_bn_relu(128, 128))
        self.pool = nn.MaxPool2d(2)                  # halves height and width
        self.gap = nn.AdaptiveAvgPool2d(1)           # global average pooling -> 1x1
        self.dropout = nn.Dropout(dropout)           # randomly zero 30% of features in training
        self.fc = nn.Linear(128, num_classes)        # final classifier

    def forward(self, x):
        x = self.pool(self.block1(x))                # 32 x 14 x 14
        x = self.pool(self.block2(x))                # 64 x 7 x 7
        x = self.block3(x)                           # 128 x 7 x 7  (Grad-CAM uses this)
        x = self.gap(x).flatten(1)                   # 128
        return self.fc(self.dropout(x))              # 7 logits (unnormalised scores)


def d4_views(x):
    """The 8 flips/rotations of a batch (N, 3, H, W): 4 rotations, each with and without a flip."""
    views = []
    for flip in [False, True]:
        base = torch.flip(x, dims=[3]) if flip else x
        for k in range(4):
            views.append(torch.rot90(base, k, dims=[2, 3]))
    return views


@torch.no_grad()                                     # no gradients needed for prediction
def predict_logits(model, x, tta=False):
    """Logits for a normalised batch. With tta=True, average the logits of the 8 views."""
    model.eval()                                     # BatchNorm/Dropout in inference mode
    if not tta:
        return model(x)
    return torch.stack([model(v) for v in d4_views(x)]).mean(dim=0)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint(path):
    """Load a saved checkpoint -> (model, checkpoint dict with mean/std/config)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = SmallCNN()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


if __name__ == "__main__":
    m = SmallCNN()
    print(m)
    print("parameters:", count_parameters(m))
    print("output shape:", m(torch.zeros(2, 3, 28, 28)).shape)   # expect (2, 7)
