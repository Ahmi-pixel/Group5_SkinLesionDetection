"""
app.py - Gradio web demo for the DermaMNIST skin-lesion classifier.

Run:  python app.py   then open http://127.0.0.1:7860

Upload an image -> it is centre-cropped and resized to 28x28 -> the CNN gives
the top-3 classes, a malignant-risk score (P(akiec) + P(bcc) + P(mel)) and a
Grad-CAM heatmap. If the model's confidence is below the threshold chosen on
the validation set, it shows an "UNCERTAIN" warning.

NOT A MEDICAL DIAGNOSIS.
"""

import os

# Privacy: switch off Gradio's usage telemetry BEFORE gradio is imported, so this app
# makes no calls to Gradio's servers. Uploaded images are processed only on this computer.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr                          # noqa: E402  (must come after the line above)
from PIL import Image                        # noqa: E402

from src import config as C                  # noqa: E402
from predict import Predictor, DISCLAIMER    # noqa: E402

predictor = Predictor()                     # load the model once, at start-up

# Example images (saved by src/evaluate.py from the test split).
EXAMPLES = sorted(str(p) for p in C.EXAMPLES_DIR.glob("*.png"))


def classify(image):
    """Called by Gradio on every upload. Returns (label dict, risk text, heatmap, input view)."""
    try:
        r = predictor(image)
    except ValueError as e:                 # no image / too small: show the reason, no crash
        return {}, f"### ⚠️ {e}", None, None

    lines = []
    if r["uncertain"]:
        lines.append(f"## ⚠️ UNCERTAIN – consult a dermatologist\n"
                     f"Model confidence {r['confidence']:.1%} is below the "
                     f"{r['threshold']:.0%} threshold chosen on the validation set.")
    risk = r["malignant_risk"]
    level = "HIGH" if risk >= 0.5 else "moderate" if risk >= 0.2 else "low"
    lines.append(f"### Malignant-risk score: {risk:.1%} ({level})\n"
                 "Sum of probabilities for akiec, bcc and mel (the classes that need a doctor).")
    if risk >= 0.5:
        lines.append("**Please see a dermatologist about this lesion.**")
    top_name = r["top3"][0][0]
    lines.append(f"Top class: **{top_name}**, {C.CLASS_LONG[top_name]}")
    for w in r["warnings"]:
        lines.append(f"_Note: {w}_")

    # gr.Label shows a bar for each class; we pass only the top 3.
    labels = {f"{n} – {C.CLASS_LONG[n]}": p for n, p in r["top3"]}
    view_28 = Image.fromarray(r["input_28"]).resize((224, 224), Image.NEAREST)
    return labels, "\n\n".join(lines), r["gradcam"], view_28


# Gradio keeps temporary copies of uploaded images in its cache folder. delete_cache=(600, 600)
# removes every copy older than 10 minutes, checking every 10 minutes (and all of them when the
# app restarts). analytics_enabled=False turns off telemetry for this app.
with gr.Blocks(title="DermaMNIST Skin Lesion Classifier", analytics_enabled=False,
               delete_cache=(600, 600)) as demo:
    gr.Markdown("# Skin Lesion Classification (DermaMNIST)\n"
                "Group 5 · Artificial Intelligence · University of Lahore")
    gr.Markdown(f"> **Disclaimer:** {DISCLAIMER}")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Upload a dermoscopy image", image_mode=None)
            btn = gr.Button("Classify", variant="primary")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=inp, label="Examples from the DermaMNIST test set")
        with gr.Column():
            out_label = gr.Label(num_top_classes=3, label="Top-3 predictions")
            out_text = gr.Markdown()
            with gr.Row():
                out_cam = gr.Image(label="Grad-CAM (red = most important)")
                out_in = gr.Image(label="What the model sees (28×28)")
    btn.click(classify, inputs=inp, outputs=[out_label, out_text, out_cam, out_in])
    inp.upload(classify, inputs=inp, outputs=[out_label, out_text, out_cam, out_in])

if __name__ == "__main__":
    demo.launch()
