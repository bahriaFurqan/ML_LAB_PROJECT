"""Central configuration: paths, column names, class names and hyper-parameters."""
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "AMD_longitudinal_MEH_v4.csv"
TRAIN_CSV = DATA_DIR / "Train.csv"
TEST_CSV = DATA_DIR / "test.csv"
CKPT_DIR = ROOT / "checkpoints"
BEST_CKPT = CKPT_DIR / "best_model.pt"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED = 42

# ----------------------------------------------------------------------------
# Columns
# ----------------------------------------------------------------------------
TARGET = "grouped_VA"
GROUP = "ID"  # one ID = one eye; many visits per ID -> split by this column

OCT_COLS = [
    "Neurosensory",
    "RPE",
    "IRF",
    "SRF",
    "SHRM",
    "Drusenoid_PED",
    "Serous_PED",
    "Fibrovascular_PED",
]
META_COLS = ["Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity", "grouped_age"]
RAW_COLS = (
    [GROUP, "DaysSinceBaseline", "Eye", "FirstTreatedEye", "Gender"]
    + OCT_COLS
    + ["grouped_ethnicity", "grouped_age", TARGET]
)

# Ordered target classes (ETDRS letters). Order matters for the ordinal head.
CLASS_NAMES = ["0-35", "36-52", "53-69", "ge70"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
NUM_CLASSES = len(CLASS_NAMES)
CLASS_DESCRIPTIONS = {
    "0-35": "0-35 ETDRS letters - severe visual impairment (about 20/200 or worse)",
    "36-52": "36-52 ETDRS letters - moderate impairment (about 20/160 to 20/80)",
    "53-69": "53-69 ETDRS letters - mild impairment (about 20/80 to 20/40)",
    "ge70": "70+ ETDRS letters - good vision (about 20/40 or better)",
}

AGE_ORDER = ["50-59", "60-69", "70-79", "ge80"]
ETHNICITIES = ["White", "Black", "Asian", "Other or unknown"]
EYES = ["Left", "Right"]
GENDERS = ["Female", "Male"]

# Voxel size in micrometres (A-scan x B-scan x C-scan), from the dataset README.
VOXEL_UM = (2.60, 11.72, 47.24)

# ----------------------------------------------------------------------------
# Model + training hyper-parameters (Residual MLP + CORAL)
# Update these after running notebook 04 (ablation & tuning).
# ----------------------------------------------------------------------------
MODEL_CFG = dict(
    hidden=128,        # best in the first tuning run (notebook 04)
    n_blocks=2,
    neck=128,
    dropout=0.3,
    neck_dropout=0.2,
    head="coral",      # "coral" (ordinal) or "softmax"
    residual=True,     # False -> plain MLP (ablation)
)

# Visit-history features (earlier visits of the same eye; see src/features.py).
USE_HISTORY = True

# Final model = average of models trained with these seeds (seed ensemble).
ENSEMBLE_SEEDS = [42, 43, 44, 45, 46]

TRAIN_CFG = dict(
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=1024,
    max_epochs=150,
    patience=15,
    label_smoothing=0.05,  # used only by the softmax head
    grad_clip=1.0,
)

# ----------------------------------------------------------------------------
# Plot colours (validated reference palette)
# ----------------------------------------------------------------------------
# Ordinal blue ramp for the 4 VA classes (worst -> best vision).
CLASS_COLORS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
# Fixed-order categorical hues for models / series.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def ensure_dirs() -> None:
    for d in (DATA_DIR, CKPT_DIR, RESULTS_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
