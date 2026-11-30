"""Save / load the best checkpoint and predict on raw DataFrames (used by test.py + GUI)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from . import config as C
from .features import FeatureProcessor
from .models import ResidualMLP, SeedEnsemble
from .trainer import predict


def save_checkpoint(path, model, processor: FeatureProcessor, info: dict,
                    val_metrics: dict, history: dict | None = None) -> None:
    """Save a single ResidualMLP or a SeedEnsemble (+ preprocessing) in ONE file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    members = list(model.members) if isinstance(model, SeedEnsemble) else [model]
    torch.save(
        {
            "model_states": [
                {k: v.detach().cpu() for k, v in m.state_dict().items()} for m in members
            ],
            "model_config": members[0].config,
            "processor": processor.to_dict(),
            "class_names": C.CLASS_NAMES,
            "info": dict(info),
            "val_metrics": val_metrics,
            "history": history or {},
        },
        path,
    )
    print(f"Checkpoint saved -> {path}  ({len(members)} model(s))")


def load_checkpoint(path=C.BEST_CKPT, device=None):
    """Return (model, processor, checkpoint dict). model is a SeedEnsemble if >1 member."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    states = ckpt.get("model_states") or [ckpt["model_state"]]  # old single-model format
    members = []
    for state in states:
        m = ResidualMLP(**ckpt["model_config"])
        m.load_state_dict(state)
        members.append(m.to(device).eval())
    model = SeedEnsemble(members).to(device).eval() if len(members) > 1 else members[0]
    processor = FeatureProcessor.from_dict(ckpt["processor"])
    return model, processor, ckpt


def predict_df(model, processor: FeatureProcessor, df: pd.DataFrame, device=None):
    """Raw rows (same columns as Train.csv, target optional) -> (pred idx, proba).

    With history features, pass ALL visits of each eye; every row gets a prediction
    that uses only that eye's earlier visits.
    """
    device = device or next(model.parameters()).device
    X = processor.transform(df)
    return predict(model, X, device)
