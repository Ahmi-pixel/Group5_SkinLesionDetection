"""
app.py - Gradio web demo for the DermaMNIST skin-lesion classifier.

Run:  python app.py   then open http://127.0.0.1:7860

Upload an image -> it is centre-cropped and resized to 28x28 -> the CNN gives
the top-3 classes, a malignant-risk score (P(akiec) + P(bcc) + P(mel)) and a
Grad-CAM heatmap. If the model's confidence is below the threshold chosen on
the validation set, it shows an "UNCERTAIN" warning.

NOT A MEDICAL DIAGNOSIS.
"""

import gradio as gr
from PIL import Image

from src import config as C
from predict import Predictor, DISCLAIMER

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


with gr.Blocks(title="DermaMNIST Skin Lesion Classifier") as demo:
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
