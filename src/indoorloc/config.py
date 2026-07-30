"""
config.py — IndoorLoc-v2 configuration.
Dataset: CETC331 (SODIndoorLoc) only.
10 seeds, all from scratch, new Drive folder to avoid cache conflicts.
"""

import os
import torch

# ─────────────────────────────────────────────
#  Paths — new folder to avoid old cache conflicts
# ─────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR      = os.path.join(BASE_DIR, "cache")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR    = os.path.join(BASE_DIR, "results")
OPTUNA_DIR     = os.path.join(BASE_DIR, "optuna")
LOG_FILE       = os.path.join(BASE_DIR, "run_log.txt")

for d in [CACHE_DIR, CHECKPOINT_DIR, RESULTS_DIR, OPTUNA_DIR]:
    os.makedirs(d, exist_ok=True)

# ─────────────────────────────────────────────
#  Datasets — 3 buildings
# ─────────────────────────────────────────────
DATASET_NAME = "CETC331"   # default (kept for legacy)
MISSING_RSSI  = 100
REPLACED_RSSI = -100

DATASET_URLS = {
    "CETC331": {
        "train": "https://raw.githubusercontent.com/bijingxue/SODIndoorLoc/main/CETC331/Training_CETC331.csv",
        "test":  "https://raw.githubusercontent.com/bijingxue/SODIndoorLoc/main/CETC331/Testing_CETC331.csv",
    },
    "HCXY": {
        "train": "https://raw.githubusercontent.com/renwudao24/SODIndoorLoc/main/HCXY/Training_HCXY_AP_Avg.csv",
        "test":  "https://raw.githubusercontent.com/renwudao24/SODIndoorLoc/main/HCXY/Testing_HCXY_AP.csv",
    },
    "SYL": {
        "train": "https://raw.githubusercontent.com/renwudao24/SODIndoorLoc/main/SYL/Training_SYL_AP_Avg.csv",
        "test":  "https://raw.githubusercontent.com/renwudao24/SODIndoorLoc/main/SYL/Testing_SYL_AP.csv",
    },
}

# Legacy aliases
TRAIN_URL = DATASET_URLS["CETC331"]["train"]
TEST_URL  = DATASET_URLS["CETC331"]["test"]

# ─────────────────────────────────────────────
#  Seeds — 10 seeds, all from scratch
# ─────────────────────────────────────────────
SEEDS = [42, 59, 7, 13, 21, 3, 17, 99, 123, 256]

# ─────────────────────────────────────────────
#  TDA
# ─────────────────────────────────────────────
TDA_METERS_PER_PIXEL  = 0.5
TDA_MIN_DIM           = 32
TDA_MAX_DIM           = 512
TDA_N_CHANNELS        = 6
TDA_PCA_COMPONENTS    = 32
TDA_N_SCALAR_FEATURES = 4 + TDA_PCA_COMPONENTS

# ─────────────────────────────────────────────
#  Graph (GAT)
# ─────────────────────────────────────────────
GAT_K_NEIGHBORS = 10
GAT_HEADS       = 4
GAT_OUT_DIM     = 128

# ─────────────────────────────────────────────
#  Transformer
# ─────────────────────────────────────────────
TF_HEADS   = 4
TF_LAYERS  = 3
TF_DIM     = 128
TF_FF_DIM  = 256
TF_DROPOUT = 0.4
TF_OUT_DIM = 128

# ─────────────────────────────────────────────
#  CNN
# ─────────────────────────────────────────────
CNN_OUT_DIM = 256

# ─────────────────────────────────────────────
#  MLP / Fusion
# ─────────────────────────────────────────────
FUSION_HIDDEN  = 256
MLP_HIDDEN     = [256, 128]
TDA_MLP_HIDDEN = [128, 64]

# ─────────────────────────────────────────────
#  Training
# ─────────────────────────────────────────────
N_EPOCHS              = 50
BATCH_SIZE            = 64
LR                    = 1e-3
WEIGHT_DECAY          = 3e-4
WARMUP_EPOCHS         = 5
PATIENCE              = 12
LOG_EVERY             = 5
STOCHASTIC_DEPTH_PROB = 0.2
ROLLING_KEEP          = 3   # periodic checkpoints to keep

# ─────────────────────────────────────────────
#  Contrastive pre-training
# ─────────────────────────────────────────────
CONTRASTIVE_EPOCHS = 10
CONTRASTIVE_MARGIN = 3.0
CONTRASTIVE_TEMP   = 0.07

# ─────────────────────────────────────────────
#  TTA
# ─────────────────────────────────────────────
TTA_N_PASSES  = 8
TTA_NOISE_STD = 1.0

# ─────────────────────────────────────────────
#  Optuna — RELoc only, faithful to paper
# ─────────────────────────────────────────────
OPTUNA_N_TRIALS    = 30
OPTUNA_CV_FOLDS    = 5
RFECV_MIN_FEATURES = 30
RFECV_STEP         = 1
RFECV_CV_FOLDS     = 5

RELOC_OPTUNA_SPACE = {
    "n_estimators":      (100, 1000),
    "criterion":         ["squared_error", "absolute_error"],
    "max_depth":         (5, 50),
    "min_samples_split": (2, 20),
    "min_samples_leaf":  (1, 10),
    "max_features":      ["sqrt", "log2", None],
}

# ─────────────────────────────────────────────
#  Device
# ─────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────
#  Models
# ─────────────────────────────────────────────
MODEL_NAMES = [
    "MLP",
    "RELoc",
    "RELoc_TDA",
    "TDA_MLP",
    "TripleStream_2B",
    "TripleStream_3B",
    "HybridLoc",
    "ET",
    "XGBoost",
    "SVM",
    "ANN",
    "DNN",
    "GNN",
]

MODEL_COLORS = {
    "MLP":             "#7f7f7f",
    "RELoc":           "#1f77b4",
    "RELoc_TDA":       "#aec7e8",
    "TDA_MLP":         "#ff7f0e",
    "TripleStream_2B": "#2ca02c",
    "TripleStream_3B": "#d62728",
    "HybridLoc":       "#9467bd",
    "ET":              "#8c564b",
    "XGBoost":         "#e377c2",
    "SVM":             "#bcbd22",
    "ANN":             "#17becf",
    "DNN":             "#f7b6d2",
    "GNN":             "#c5b0d5",
}

MODEL_LABELS = {
    "MLP":             "MLP",
    "RELoc":           "RELoc",
    "RELoc_TDA":       "RELoc+TDA",
    "TDA_MLP":         "TDA-MLP",
    "TripleStream_2B": "TripleStream-2B",
    "TripleStream_3B": "TripleStream-3B",
    "HybridLoc":       "HybridLoc",
    "ET":              "ET",
    "XGBoost":         "XGBoost",
    "SVM":             "SVM",
    "ANN":             "ANN",
    "DNN":             "DNN",
    "GNN":             "GNN",
}

# ─────────────────────────────────────────────
#  New model hyperparameters (fixed, no Optuna)
# ─────────────────────────────────────────────
ET_PARAMS = dict(
    n_estimators=500,
    criterion="squared_error",
    max_features=1.0,
    min_samples_split=2,
    min_samples_leaf=1,
    n_jobs=-1,
)

XGB_PARAMS = dict(
    n_estimators=500,
    max_depth=50,
    learning_rate=0.01,
    objective="reg:squarederror",
    colsample_bytree=0.1,
    min_child_weight=1,
    subsample=1.0,
    colsample_bylevel=1.0,
    tree_method="hist",  # auto-uses GPU if available
    verbosity=0,
    n_jobs=-1,
)

SVM_PARAMS = dict(kernel="rbf", C=1, gamma=0.01, epsilon=0.001)

ANN_PARAMS = dict(
    hidden_layer_sizes=(256, 128, 64),
    max_iter=500,
    learning_rate="constant",
    solver="adam",
    activation="relu",
    early_stopping=True,
    n_iter_no_change=20,
)

DNN_PARAMS = dict(hidden_layers=[256, 128, 64], learning_rate=0.01, dropout=0.3, epochs=100)
GNN_PARAMS = dict(learning_rate=0.001, dropout=0.3, batch_size=8, epochs=150)

EVAL_MODES    = ["2D", "3D"]
MODEL_3D_ONLY = {"HybridLoc"}
ALL_BUILDINGS = ["CETC331", "HCXY", "SYL"]
