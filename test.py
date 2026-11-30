"""Evaluate the saved best checkpoint on the held-out test set (data/test.csv).

Usage (from the project root):
    python test.py
    python test.py --ckpt checkpoints/best_model.pt --csv data/test.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src import config as C
from src.data import encode_labels
from src.inference import load_checkpoint, predict_df
from src.metrics import compute_metrics, format_metrics, report
from src.plots import (plot_confusion, plot_error_distance, plot_pr, plot_roc,
                       setup_style)
from src.utils import get_device


def main():
    p = argparse.ArgumentParser(description="Test the best checkpoint")
    p.add_argument("--ckpt", type=Path, default=C.BEST_CKPT)
    p.add_argument("--csv", type=Path, default=C.TEST_CSV)
    args = p.parse_args()

    C.ensure_dirs()
    setup_style()
    device = get_device()

    model, processor, ckpt = load_checkpoint(args.ckpt, device)
    print(f"Loaded {args.ckpt} ({len(ckpt['model_states'])} model(s), "
          f"val macro-F1 {ckpt['info']['best_val_macro_f1']:.4f})")

    test_df = pd.read_csv(args.csv)
    y_test = encode_labels(test_df[C.TARGET])
    pred, proba = predict_df(model, processor, test_df, device)

    m = compute_metrics(y_test, pred, proba)
    print(f"\nTest set: {len(test_df):,} rows, {test_df[C.GROUP].nunique():,} eyes")
    print("Test:", format_metrics(m))
    print(report(y_test, pred))

    plot_confusion(y_test, pred, "Test confusion matrix - ResMLP + CORAL",
                   path=C.FIG_DIR / "test_confusion.png")
    plot_roc(y_test, proba, path=C.FIG_DIR / "test_roc.png")
    plot_pr(y_test, proba, path=C.FIG_DIR / "test_pr.png")
    plot_error_distance(y_test, pred, path=C.FIG_DIR / "test_error_distance.png")

    with open(C.RESULTS_DIR / "test_metrics.json", "w") as f:
        json.dump(m, f, indent=2)
    pd.DataFrame({"ID": test_df[C.GROUP], "true": test_df[C.TARGET],
                  "pred": [C.CLASS_NAMES[i] for i in pred]}).to_csv(
        C.RESULTS_DIR / "test_predictions.csv", index=False)
    print(f"Saved metrics, predictions and figures to {C.RESULTS_DIR}")


if __name__ == "__main__":
    main()
