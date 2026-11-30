# Visual Acuity Group Prediction: Residual MLP + CORAL

Predicts `grouped_VA` (0-35, 36-52, 53-69, ≥70 ETDRS letters) from OCT retinal biomarkers and patient data
(Moorfields wet-AMD dataset, `AMD_longitudinal_MEH_v4.csv`).

## Setup (Windows, VS Code, NVIDIA GPU)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```
In VS Code, select the `.venv` interpreter / kernel for the notebooks.

## Run order

| Step | File | Output |
|---|---|---|
| 1 | `notebooks/01_preprocessing.ipynb` | `data/Train.csv`, `data/test.csv` (split by ID) |
| 2 | `notebooks/02_eda.ipynb` | EDA figures in `results/figures/` |
| 3 | `notebooks/03_baselines.ipynb` | `results/baseline_metrics.csv` |
| 4 | `notebooks/04_ablation_and_tuning.ipynb` | `results/ablation_val.csv`, `results/best_hparams.json` |
| 5 | `notebooks/05_train_resmlp_coral.ipynb` | `checkpoints/best_model.pt` |
| 6 | `notebooks/06_test_evaluation.ipynb` | test metrics, figures, `results/final_comparison.csv` |
| 7 | `streamlit run gui/app.py` | GUI in the browser |

Script versions (same pipeline):
```powershell
python train.py --make-split     # clean + split + train + save checkpoint
python test.py                   # evaluate checkpoint on data/test.csv
```

## Project layout

```
data/          raw CSV, Train.csv, test.csv
src/           config, data cleaning/split, features, models (ResMLP, CORAL, NumPy softmax),
               trainer, metrics, plots, inference
notebooks/     01-06 (run in order)
gui/app.py     Streamlit prediction app
train.py       training script
test.py        test script
checkpoints/   best_model.pt
results/       metrics + figures for the report
```

## Key design decisions
- **Split by eye ID** (`StratifiedGroupKFold`): no eye appears in both train and test.
- **Preprocessing fitted on training data only**: log1p on voxel counts, derived fluid/PED features, percentile clipping, standardisation.
- **Visit-history features** (`USE_HISTORY` in `src/config.py`): previous-visit OCT values, change since previous / first visit, running max, visit count and time gaps, using only EARLIER visits of the same eye (no VA labels, no future visits).
- **5-seed ensemble** (`ENSEMBLE_SEEDS`): the final checkpoint holds 5 models; predictions average their probabilities.
- **GUI** takes one row per visit (earlier visits optional) and predicts the latest visit; a test-set eye can be loaded for demos.
- **Class-weighted loss** for the imbalanced classes.
- **CORAL ordinal head**: uses the order of the VA classes.
- **Primary metric: macro-F1**; plus QWK, balanced accuracy, ROC-AUC.
