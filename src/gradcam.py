"""
gradcam.py - Grad-CAM heatmaps (Selvaraju et al., 2017) on the last conv block.

Grad-CAM answers: "which pixels pushed the model towards this class?"
  1. Run the image forward and keep block3's feature maps A (128 x 7 x 7).
  2. Back-propagate the chosen class score to get dScore/dA.
  3. Average the gradient over each 7x7 map -> one importance weight per channel.
  4. Heatmap = ReLU(sum over channels of weight * A); keep only positive evidence.
  5. Upsample the 7x7 heatmap to 28x28 (or to any display size) and overlay it.
"""

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.cm as cm                     # colour maps for the overlay


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model.eval()
        self.target_layer = target_layer or model.block3   # last conv block by default
        self.activations = None
        self.gradients = None
        # Hooks run automatically during forward / backward passes.
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()           # feature maps A

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()        # dScore / dA

    def __call__(self, x, class_idx=None):
        """x: normalised tensor (1, 3, 28, 28). Returns (heatmap 28x28 in 0..1, class_idx)."""
        x = x.clone().requires_grad_(True)
        logits = self.model(x)                       # forward pass (hooks save A)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1))    # explain the predicted class
        self.model.zero_grad()
        logits[0, class_idx].backward()              # backward pass (hook saves gradients)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)        # (1, 128, 1, 1)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))  # (1, 1, 7, 7)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].numpy()
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam   # scale to 0..1
        return cam, class_idx


def overlay(rgb_uint8, cam, alpha=0.45, size=None):
    """Blend a heatmap over an RGB image (H, W, 3) uint8. Returns uint8 image.

    size: optional output side length; image and heatmap are both upscaled
    smoothly (bicubic / bilinear) so the result looks clean on screen.
    """
    img = torch.from_numpy(rgb_uint8).permute(2, 0, 1).float()[None]   # (1, 3, H, W)
    heat = torch.from_numpy(cam)[None, None].float()                   # (1, 1, h, w)
    if size is not None:
        img = F.interpolate(img, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 255)
    heat = F.interpolate(heat, size=img.shape[-2:], mode="bilinear", align_corners=False)
    img = img[0].permute(1, 2, 0).numpy() / 255.0
    colour = cm.jet(heat[0, 0].numpy())[..., :3]                       # heatmap -> RGB colours
    out = (1 - alpha) * img + alpha * colour
    return (out.clip(0, 1) * 255).astype(np.uint8)
