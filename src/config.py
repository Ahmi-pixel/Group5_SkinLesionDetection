"""
config.py - one central place for every path, class name, seed and hyperparameter.

Every other file imports from here, so changing a value here (for example the
learning rate) changes it everywhere. This makes experiments easy to repeat.
"""

from pathlib import Path  # Path objects join folders safely on any OS

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
# ROOT is the project folder (the parent of src/). __file__ is this file's path.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"                     # where medmnist caches dermamnist.npz
OUTPUT_DIR = ROOT / "outputs"                # everything we generate goes here
MODEL_DIR = OUTPUT_DIR / "models"            # saved model checkpoints
METRIC_DIR = OUTPUT_DIR / "metrics"          # JSON / CSV results
FIGURE_DIR = OUTPUT_DIR / "figures"          # PNG plots
EXAMPLES_DIR = ROOT / "examples"             # sample images for the Gradio demo

# Name of the final model file that app.py and predict.py load.
BEST_MODEL_PATH = MODEL_DIR / "best_model.pt"
# Small JSON with the temperature and confidence threshold chosen on val.
DEPLOY_PATH = METRIC_DIR / "deployment.json"

# ----------------------------------------------------------------------------
# Dataset facts (DermaMNIST from MedMNIST v2)
# ----------------------------------------------------------------------------
IMG_SIZE = 28                                # images are 28 x 28 pixels
NUM_CLASSES = 7                              # seven lesion types
# Short names in the official label order (label 0 ... label 6).
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
# Long names, used in the app and the figures.
CLASS_LONG = {
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus (mole)",
    "vasc": "Vascular lesion",
}
# Indices of the "malignant / see a doctor" group: akiec (0), bcc (1), mel (4).
MALIGNANT_IDX = [0, 1, 4]
MEL_IDX = 4                                  # melanoma's label index

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED = 42                                    # seed for the ablation runs
SEEDS = [42, 7, 2026]                        # 3 seeds for the best config

# ----------------------------------------------------------------------------
# CNN training hyperparameters
# ----------------------------------------------------------------------------
BATCH_SIZE = 128                             # images per gradient step
LR = 2e-3                                    # AdamW learning rate
WEIGHT_DECAY = 1e-4                          # AdamW weight decay (L2-like)
MAX_EPOCHS = 60                              # upper limit on epochs
PATIENCE = 12                                # early stopping patience (epochs)
DROPOUT = 0.3                                # dropout before the final layer
NUM_THREADS = 4                              # CPU threads = physical cores (i5-11300H: 4 cores;
                                             # measured faster than 8 hyper-threads)

# Augmentation strength (only used when augmentation is switched on).
BRIGHTNESS_JITTER = 0.1                      # add a random value in [-0.1, 0.1]
CONTRAST_JITTER = 0.1                        # scale contrast by [0.9, 1.1]

# Ablation configurations. Each one switches features on or off.
#   A: plain cross-entropy, no augmentation
#   B: + augmentation
#   C: + augmentation + class-weighted cross-entropy
CONFIGS = {
    "A": {"augment": False, "class_weights": False},
    "B": {"augment": True, "class_weights": False},
    "C": {"augment": True, "class_weights": True},
}

# ----------------------------------------------------------------------------
# Evaluation settings
# ----------------------------------------------------------------------------
ECE_BINS = 15                                # bins for expected calibration error
# The app warns "UNCERTAIN" below a confidence threshold. evaluate.py picks the
# lowest threshold whose kept val predictions reach this accuracy.
TARGET_SELECTIVE_ACC = 0.90

# Published MedMNIST v2 benchmark (Yang et al., 2023, Scientific Data, Table 4),
# DermaMNIST test set, ResNet-18 trained at 28 x 28 resolution.
BENCHMARK = {"model": "ResNet-18 (28px), MedMNIST v2", "auc": 0.917, "acc": 0.735}
