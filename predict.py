"""
predict.py - classify one skin-lesion image from the command line.

Usage:
    python predict.py path/to/image.jpg

The same functions (preprocess, Predictor) are imported by app.py, so the CLI
and the web demo always give identical results.

NOT A MEDICAL DIAGNOSIS. This is a student project trained on 28x28 images.
"""

import argparse
import json
import sys

import numpy as np
import torch
from PIL import Image, ImageOps

from src import config as C
from src.gradcam import GradCAM, overlay
from src.model import load_checkpoint, predict_logits

MIN_SIDE = 8            # images smaller than 8x8 pixels carry no useful information
DISCLAIMER = ("This is NOT a medical diagnosis. It is a student project trained on small, "
              "low-resolution images. Always see a qualified dermatologist about any skin concern.")


def preprocess(img):
    """PIL image of any mode/size -> (uint8 array 28x28x3, list of warnings).

    Steps: fix EXIF rotation -> convert to RGB -> centre-crop to a square ->
    resize to 28x28. Raises ValueError for missing or unusably small images.
    """
    if img is None:
        raise ValueError("No image provided. Please upload a photo of the skin lesion.")
    warnings = []
    img = ImageOps.exif_transpose(img)                    # phone photos store rotation in EXIF
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        # Transparent parts would otherwise turn black; paste onto a white background.
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])             # alpha channel as the mask
        img = bg
        warnings.append("Transparent image: transparency replaced with white.")
    elif img.mode != "RGB":
        if img.mode in ("L", "1", "I", "I;16", "F"):
            warnings.append("Grayscale image: the model was trained on colour images, "
                            "so results are less reliable.")
        img = img.convert("RGB")                          # grayscale -> 3 identical channels

    w, h = img.size
    if min(w, h) < MIN_SIDE:
        raise ValueError(f"Image is too small ({w}x{h}). Please use at least {MIN_SIDE}x{MIN_SIDE} pixels.")
    side = min(w, h)                                      # centre crop to a square
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    if side < C.IMG_SIZE:
        warnings.append(f"Small image ({w}x{h}) was upscaled to 28x28.")
        img = img.resize((C.IMG_SIZE, C.IMG_SIZE), Image.BICUBIC)
    else:
        # BOX = average of all source pixels in each output pixel (good for downscaling).
        img = img.resize((C.IMG_SIZE, C.IMG_SIZE), Image.BOX)
    return np.array(img, dtype=np.uint8), warnings   # np.array copies -> writable array


class Predictor:
    """Loads the final model and the val-chosen temperature and threshold once."""

    def __init__(self):
        if not C.BEST_MODEL_PATH.exists() or not C.DEPLOY_PATH.exists():
            raise FileNotFoundError("Model not found. Run ./run_all.sh first.")
        self.model, ck = load_checkpoint(C.BEST_MODEL_PATH)
        dep = json.load(open(C.DEPLOY_PATH))
        self.T = dep["temperature"]                       # temperature-scaling value
        self.threshold = dep["confidence_threshold"]      # below this -> UNCERTAIN
        self.mean = torch.tensor(ck["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(ck["std"]).view(1, 3, 1, 1)
        self.cam = GradCAM(self.model)

    def __call__(self, pil_img):
        arr, warnings = preprocess(pil_img)
        x = torch.from_numpy(arr).float().permute(2, 0, 1)[None] / 255.0
        x = (x - self.mean) / self.std                    # same normalisation as training
        logits = predict_logits(self.model, x, tta=True)  # 8-way TTA, as in evaluate.py
        probs = torch.softmax(logits / self.T, dim=1)[0].numpy()
        top3 = np.argsort(probs)[::-1][:3]                # indices of the 3 largest
        heat, _ = self.cam(x, class_idx=int(top3[0]))     # explain the top class
        return {
            "probs": {C.CLASS_NAMES[i]: float(probs[i]) for i in range(C.NUM_CLASSES)},
            "top3": [(C.CLASS_NAMES[i], float(probs[i])) for i in top3],
            "malignant_risk": float(probs[C.MALIGNANT_IDX].sum()),
            "confidence": float(probs.max()),
            "uncertain": bool(probs.max() < self.threshold),
            "threshold": self.threshold,
            "input_28": arr,
            "gradcam": overlay(arr, heat, size=224),
            "warnings": warnings,
        }


def main():
    parser = argparse.ArgumentParser(description="Classify a skin lesion image (not a diagnosis).")
    parser.add_argument("image", help="path to an image file (jpg, png, ...)")
    args = parser.parse_args()
    try:
        img = Image.open(args.image)
        result = Predictor()(img)
    except (FileNotFoundError, ValueError, OSError) as e:
        print("Error:", e)
        sys.exit(1)

    for w in result["warnings"]:
        print("Note:", w)
    print("Top-3 predictions:")
    for name, p in result["top3"]:
        print(f"  {name:6s} {p:6.1%}  {C.CLASS_LONG[name]}")
    print(f"Malignant-risk score (akiec + bcc + mel): {result['malignant_risk']:.1%}")
    if result["uncertain"]:
        print(f"UNCERTAIN (confidence {result['confidence']:.1%} < {result['threshold']:.0%}): "
              "consult a dermatologist.")
    print("\n" + DISCLAIMER)


if __name__ == "__main__":
    main()
