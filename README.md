# Skin Lesion Classification on DermaMNIST

**Group 5 · Artificial Intelligence (Category B: Deep Learning / Vision) · University of Lahore**
Instructors: Asif Ahsan & M. Ahsan Shakeel

We classify 28×28 dermoscopy images into 7 skin-lesion types. We compare a small CNN trained from scratch with classical machine-learning baselines and flag the malignant group (akiec, bcc, mel) as "see a doctor". The project includes Grad-CAM explanations, calibrated confidence with an "UNCERTAIN" warning, and a Gradio demo. Everything trains on a laptop CPU (no GPU).

> ⚠️ **Not a medical diagnosis.** This is a student project trained on very low-resolution images. It must not be used to make decisions about anyone's health.

## Team

| Member | Student ID | Responsible for |
|---|---|---|
| Syed Ahmad Ali Shah | 70147064 | `src/model.py`, `src/train.py` (CNN architecture, training, ablation, seeds) |
| Jawad Raza | 70146212 | `src/data.py`, `src/baseline.py` (data loading, normalisation, augmentation, classical baselines) |
| Umair Sajid | 70146750 | `src/metrics.py`, `src/evaluate.py`, `src/gradcam.py` (metrics, final evaluation, figures, calibration, Grad-CAM) |
| Ahmer Khalid | 70149296 | `app.py`, `predict.py`, `README.md` (Gradio demo, command-line tool, documentation) |

## Dataset

**DermaMNIST** from MedMNIST v2 (Yang et al., 2023), derived from **HAM10000** (Tschandl et al., 2018). The images are 28×28 RGB and we use the official split: **7007 train / 1003 val / 2005 test**.

| Label | Class | Meaning | Group |
|---|---|---|---|
| 0 | akiec | Actinic keratosis / intraepithelial carcinoma | malignant |
| 1 | bcc | Basal cell carcinoma | malignant |
| 2 | bkl | Benign keratosis-like lesion | benign |
| 3 | df | Dermatofibroma | benign |
| 4 | mel | Melanoma | malignant |
| 5 | nv | Melanocytic nevus (mole) | benign |
| 6 | vasc | Vascular lesion | benign |

The data is heavily imbalanced: **nv is 67.0% of the training set**, and df is only 1.1%. All tuning (hyperparameters, best config, temperature, confidence threshold) is done on **val**. The **test** split is used once, in `src/evaluate.py`.

## Method

- **Baselines** (`src/baseline.py`):
  - majority class;
  - logistic regression on raw pixels (`class_weight="balanced"`);
  - random forest and RBF SVM on hand-crafted features: HSV colour histograms, RGB mean/std, an LBP texture histogram and HOG.
  - Hyperparameters are chosen by val macro F1.
- **CNN** (`src/model.py`): 3 conv blocks (32/64/128 channels), each with two 3×3 conv + BatchNorm + ReLU layers. Max-pool after blocks 1 and 2, then global average pooling, dropout 0.3 and a linear layer to 7 classes. 288k parameters.
- **Training** (`src/train.py`): AdamW (lr 2e-3, weight decay 1e-4), cosine LR schedule, up to 60 epochs, early stopping on val macro F1 (patience 12).
  - Ablation:
    - **A** plain cross-entropy;
    - **B** + augmentation (flips, 90° rotations, small brightness/contrast jitter);
    - **C** + augmentation + class-weighted cross-entropy (weights ∝ 1/√frequency).
  - The best config on val is re-trained with seeds 42, 7 and 2026.
- **Evaluation** (`src/evaluate.py`):
  - 8-way flip/rotation test-time augmentation (TTA);
  - temperature scaling fitted on val, with ECE before and after;
  - a confidence threshold chosen on val, below which the app says **UNCERTAIN**;
  - Grad-CAM on the last conv block (`src/gradcam.py`).
- **Malignant risk** = P(akiec) + P(bcc) + P(mel). Malignant sensitivity and specificity use a cut-off of 0.5.

## Results

All numbers are on the **test set (2005 images)**, copied from [outputs/metrics/results_table.csv](outputs/metrics/results_table.csv). "Malig." means the malignant group (akiec + bcc + mel), with P(malignant) ≥ 0.5 as the cut-off. ECE uses 15 bins.

| Model | Acc | Bal. acc | Macro F1 | Macro AUC | Mel. recall | Malig. sens. | Malig. spec. | Malig. AUC | ECE |
|---|---|---|---|---|---|---|---|---|---|
| Majority class | 0.669 | 0.143 | 0.115 | 0.500 | 0.000 | 0.000 | 1.000 | 0.500 | 0.001 |
| LogReg (pixels) | 0.531 | 0.483 | 0.353 | 0.851 | 0.453 | 0.513 | 0.778 | 0.733 | 0.043 |
| Random forest (features) | 0.719 | 0.381 | 0.377 | 0.883 | 0.430 | 0.503 | 0.905 | 0.847 | 0.199 |
| RBF SVM (features) | 0.728 | 0.304 | 0.328 | 0.875 | 0.251 | 0.360 | 0.947 | 0.850 | 0.036 |
| CNN-A (seed 42) | 0.755 | 0.559 | 0.566 | 0.917 | 0.502 | 0.633 | 0.894 | 0.877 | 0.154 |
| CNN-B (seed 42) | 0.781 | 0.511 | 0.537 | 0.939 | 0.408 | 0.548 | 0.938 | 0.909 | 0.027 |
| CNN-C (seed 42) | 0.748 | 0.604 | 0.573 | 0.935 | 0.583 | 0.714 | 0.870 | 0.901 | 0.027 |
| CNN-C + TTA, 3 seeds (mean ± std) | 0.738 ± 0.014 | 0.582 ± 0.030 | 0.555 ± 0.032 | 0.930 ± 0.008 | 0.544 ± 0.062 | 0.685 ± 0.029 | 0.871 ± 0.007 | 0.893 ± 0.010 | 0.028 ± 0.007 |
| **Final: CNN-C seed 42 + TTA + temp. scaling** | **0.755** | **0.620** | **0.585** | **0.938** | **0.561** | **0.719** | **0.877** | **0.906** | **0.020** |
| Published: ResNet-18 (28px), MedMNIST v2 | 0.735 | – | – | 0.917 | – | – | – | – | – |

**Ablation, chosen on validation** (seed 42; val macro F1 from [train_summary.json](outputs/metrics/train_summary.json)):

| Config | What changes | Val macro F1 | Best epoch / epochs run |
|---|---|---|---|
| A | plain cross-entropy, no augmentation | 0.566 | 46 / 58 |
| B | + augmentation | 0.553 | 59 / 60 |
| C | + augmentation + class-weighted CE | 0.586 | 50 / 60 |

Config **C** had the best val macro F1. Re-trained with seeds 42, 7 and 2026, it reaches a val macro F1 of 0.567 ± 0.017. The final model is the seed with the best val macro F1 (C_seed42).

**Calibration** ([calibration.json](outputs/metrics/calibration.json)): temperature scaling fitted on val gives T = 0.95. Test ECE falls from 0.026 to 0.020.

**Confidence threshold** ([selective_prediction.json](outputs/metrics/selective_prediction.json)): we chose a threshold of 0.67 on val, the lowest that gives ≥ 90% val accuracy on the predictions the model keeps. On test the model answers 61.0% of images, with 92.0% accuracy on those (versus 75.5% on all images). 67.3% of the truly malignant test images fall below the threshold and get the "UNCERTAIN – consult a dermatologist" message.

**Comparison with the published benchmark** ([benchmark_comparison.json](outputs/metrics/benchmark_comparison.json)): MedMNIST v2 (Yang et al., 2023, Table 4) reports ResNet-18 at 28 px with ACC 0.735 and AUC 0.917 on DermaMNIST test. Our final model reaches ACC 0.755 and AUC 0.938. Our 3-seed mean is ACC 0.738 and AUC 0.930. Note that our final model uses TTA and was picked as the best of 3 seeds on val, so the 3-seed mean is the fairer comparison.

**Figures** in [outputs/figures/](outputs/figures/): `class_distribution.png`, `training_curves.png`, `confusion_matrix.png`, `per_class_recall.png`, `roc_curves.png`, `reliability_diagram.png`, `coverage_accuracy.png`, `gradcam_grid.png`.

![Confusion matrix](outputs/figures/confusion_matrix.png)

## Project structure

```
src/config.py     paths, class names, seeds, hyperparameters
src/data.py       DermaMNIST loading, train-only normalisation, augmentation
src/metrics.py    accuracy, balanced acc, macro F1/AUC, melanoma recall, malignant sens/spec/AUC, ECE
src/baseline.py   majority, logistic regression, random forest, RBF SVM
src/model.py      SmallCNN + test-time augmentation helper
src/train.py      ablation A/B/C + 3 seeds, early stopping, checkpoints
src/evaluate.py   final test evaluation, temperature scaling, threshold, figures, results table
src/gradcam.py    Grad-CAM on the last conv block
app.py            Gradio demo
predict.py        command-line prediction (shares code with app.py)
run_all.sh        baseline -> train -> evaluate
slides/           Group5_SkinLesionDetection_Slides.pptx
report/           Group5_SkinLesionDetection_Report.docx (final project report)
examples/         6 test images for the demo
outputs/          models/best_model.pt, metrics/ (JSON + results_table.csv), figures/
```

## Setup and run (Ubuntu, CPU only)

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

./run_all.sh                      # baselines -> training -> evaluation
python app.py                     # Gradio demo at http://127.0.0.1:7860
python predict.py examples/mel_test*.png
```

The dataset (about 20 MB) is downloaded automatically to `data/` on the first run.

**Runtime** on our laptop (Intel i5-11300H, 4 cores, 16 GB RAM, no GPU): about 6 min for the baselines, 35 min for CNN training (5 runs) and about 3 min for evaluation; **about 44 min end to end**. To get closer to 30 min, set `MAX_EPOCHS = 30` in `src/config.py`: training then takes at most about 20 min, about 30 min end to end. The results will then differ from the ones above.

## Limitations & Responsible AI notes

- **Very low resolution (28×28).** Fine diagnostic detail is lost, including the border, dots/globules and the pigment network. Our numbers are not comparable to dermatologists or to high-resolution models.
- **Skin-type bias.** HAM10000 comes mostly from light-skinned European patients (Austria and Australia). Expect **worse performance on darker skin types**, which are common in Pakistan. The model must not be used on such patients without new, representative data and re-validation.
- **Out-of-distribution input.** The model was trained on dermoscopy images. Ordinary phone photos (different lighting, zoom, blur, hair, non-skin images) are out of distribution, and the model will still output a confident-looking class. The UNCERTAIN warning helps only partly.
- **Not a diagnostic device.** It is not clinically validated and not approved by any regulator. The app shows a clear "not a medical diagnosis" disclaimer on every page.
- **Privacy.** Skin images are sensitive health data. The demo runs locally: uploaded images never leave the computer, Gradio's telemetry is switched off, and the temporary copies Gradio keeps of uploads are deleted automatically (after 10 minutes, and when the app restarts). Real deployment would need consent, secure storage and compliance with data-protection rules.
- **Misuse risks.** A "low risk" output could falsely reassure someone and delay care, and a "high risk" output could cause anxiety. For these reasons we show a malignant-risk score instead of a yes/no answer, add an UNCERTAIN warning and always advise seeing a dermatologist.

## AI assistance disclosure

Claude Code (an AI coding assistant by Anthropic) helped write the code in this repository and helped prepare our viva practice questions. The group reviewed, ran and tested all of the code, and every member understands and can explain the files they are responsible for.

## Citations

1. J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister, B. Ni. "MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification." *Scientific Data* 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8
2. P. Tschandl, C. Rosendahl, H. Kittler. "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions." *Scientific Data* 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161
3. A. Paszke et al. "PyTorch: An imperative style, high-performance deep learning library." *NeurIPS* (2019).
4. F. Pedregosa et al. "Scikit-learn: Machine learning in Python." *Journal of Machine Learning Research* 12, 2825–2830 (2011).
5. S. van der Walt et al. "scikit-image: image processing in Python." *PeerJ* 2:e453 (2014).
6. A. Abid et al. "Gradio: Hassle-free sharing and testing of ML models in the wild." *arXiv:1906.02569* (2019).
7. R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra. "Grad-CAM: Visual explanations from deep networks via gradient-based localization." *ICCV* (2017).
