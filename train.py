"""Train the Residual MLP + CORAL seed ensemble and save the best checkpoint.

Usage (from the project root, with the venv active):
    python train.py
    python train.py --epochs 200 --lr 5e-4 --hidden 512

Requires data/Train.csv (create it with notebook 01 or `python train.py --make-split`).
"""
import argparse
import json

from src import config as C
from src.data import (check_no_leakage, clean, encode_labels, load_raw,
                      stratified_group_split)
from src.features import FeatureProcessor
from src.inference import save_checkpoint
from src.metrics import compute_metrics, format_metrics, report
from src.models import build_model, count_parameters
from src.plots import plot_confusion, plot_history, setup_style
from src.trainer import predict, train_ensemble
from src.utils import get_device, set_seed

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Train Residual MLP + CORAL")
    p.add_argument("--make-split", action="store_true",
                   help="clean the raw CSV and (re)create Train.csv / test.csv first")
    p.add_argument("--epochs", type=int, default=C.TRAIN_CFG["max_epochs"])
    p.add_argument("--lr", type=float, default=C.TRAIN_CFG["lr"])
    p.add_argument("--batch-size", type=int, default=C.TRAIN_CFG["batch_size"])
    p.add_argument("--patience", type=int, default=C.TRAIN_CFG["patience"])
    p.add_argument("--hidden", type=int, default=C.MODEL_CFG["hidden"])
    p.add_argument("--blocks", type=int, default=C.MODEL_CFG["n_blocks"])
    p.add_argument("--dropout", type=float, default=C.MODEL_CFG["dropout"])
    p.add_argument("--head", choices=["coral", "softmax"], default=C.MODEL_CFG["head"])
    p.add_argument("--seed", type=int, default=C.ENSEMBLE_SEEDS[0], help="first seed")
    p.add_argument("--n-models", type=int, default=len(C.ENSEMBLE_SEEDS),
                   help="ensemble size (1 = single model)")
    return p.parse_args()


def make_split():
    df, _ = clean(load_raw())
    train_df, test_df = stratified_group_split(df, n_splits=5)
    check_no_leakage(train_df, test_df)
    train_df.to_csv(C.TRAIN_CSV, index=False)
    test_df.to_csv(C.TEST_CSV, index=False)
    print(f"Saved {C.TRAIN_CSV.name} ({len(train_df):,} rows) and {C.TEST_CSV.name} ({len(test_df):,} rows)")


def main():
    args = parse_args()
    C.ensure_dirs()
    set_seed(args.seed)
    setup_style()
    device = get_device()

    if args.make_split or not C.TRAIN_CSV.exists():
        make_split()

    # ---- train / validation split BY ID inside Train.csv
    full_train = pd.read_csv(C.TRAIN_CSV)
    tr_df, va_df = stratified_group_split(full_train, n_splits=5, seed=C.SEED)
    check_no_leakage(tr_df, va_df, names=("train", "val"))

    # ---- preprocessing fitted on the training part only
    processor = FeatureProcessor(use_history=C.USE_HISTORY).fit(tr_df)
    X_tr, X_va = processor.transform(tr_df), processor.transform(va_df)
    y_tr, y_va = encode_labels(tr_df[C.TARGET]), encode_labels(va_df[C.TARGET])
    print(f"X_train {X_tr.shape}  X_val {X_va.shape}")

    model_cfg = dict(hidden=args.hidden, n_blocks=args.blocks, dropout=args.dropout, head=args.head)
    train_cfg = dict(max_epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                     patience=args.patience)
    print(build_model(X_tr.shape[1], model_cfg))
    print(f"Trainable parameters per member: {count_parameters(build_model(X_tr.shape[1], model_cfg)):,}")

    seeds = list(range(args.seed, args.seed + args.n_models))
    ensemble, histories, infos = train_ensemble(
        lambda: build_model(X_tr.shape[1], model_cfg), X_tr, y_tr, X_va, y_va, device,
        seeds, train_cfg)

    for m, inf in zip(ensemble.members, infos):
        p, pr = predict(m, X_va, device)
        print(f"seed {inf['seed']}: val {format_metrics(compute_metrics(y_va, p, pr))}")
    pred, proba = predict(ensemble, X_va, device)
    val_metrics = compute_metrics(y_va, pred, proba)
    print(f"\nEnsemble of {len(seeds)} - validation:", format_metrics(val_metrics))
    print(report(y_va, pred))

    info = {"seeds": seeds, "best_epoch": infos[0]["best_epoch"],
            "member_best_epochs": [i["best_epoch"] for i in infos],
            "best_val_macro_f1": val_metrics["macro_f1"], "train_cfg": infos[0]["train_cfg"]}
    save_checkpoint(C.BEST_CKPT, ensemble, processor, info, val_metrics, histories[0])
    plot_history(histories[0], infos[0]["best_epoch"], path=C.FIG_DIR / "train_history.png")
    plot_confusion(y_va, pred, "Validation confusion matrix", path=C.FIG_DIR / "val_confusion.png")
    with open(C.RESULTS_DIR / "val_metrics.json", "w") as f:
        json.dump({"val_metrics": val_metrics, **info, "model_cfg": ensemble.config}, f, indent=2)


if __name__ == "__main__":
    main()
