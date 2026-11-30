"""Training loop for ResidualMLP (CORAL or softmax head) with early stopping."""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .metrics import compute_metrics
from .models import SeedEnsemble, coral_levels, logits_to_outputs, probs_to_pred


def class_weights(y: np.ndarray, num_classes: int = C.NUM_CLASSES) -> np.ndarray:
    """Inverse-frequency weights: w_k = N / (K * n_k). Rare classes count more."""
    counts = np.bincount(y, minlength=num_classes)
    return (len(y) / (num_classes * np.maximum(counts, 1))).astype(np.float32)


def compute_loss(logits, y, head: str, w_class: torch.Tensor, label_smoothing: float = 0.0):
    if head == "coral":
        # sum of K-1 binary cross-entropies, each sample weighted by its class weight
        levels = coral_levels(y, logits.shape[1] + 1)
        bce = F.binary_cross_entropy_with_logits(logits, levels, reduction="none").sum(dim=1)
        w = w_class[y]
        return (bce * w).sum() / w.sum()
    return F.cross_entropy(logits, y, weight=w_class, label_smoothing=label_smoothing)


@torch.no_grad()
def get_logits(model, X: torch.Tensor, batch_size: int = 8192) -> torch.Tensor:
    model.eval()
    return torch.cat([model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)])


@torch.no_grad()
def predict(model, X: np.ndarray, device, batch_size: int = 8192):
    """Return (pred, proba) as numpy arrays. Works for a single model or a SeedEnsemble."""
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    if isinstance(model, SeedEnsemble):
        model.eval()
        proba = torch.cat([model.predict_proba(Xt[i:i + batch_size])
                           for i in range(0, len(Xt), batch_size)])
        pred = probs_to_pred(proba, model.head_type)
    else:
        logits = get_logits(model, Xt, batch_size)
        pred, proba = logits_to_outputs(logits, model.head_type)
    return pred.cpu().numpy(), proba.cpu().numpy()


def train_ensemble(build_fn, X_tr, y_tr, X_va, y_va, device, seeds, train_cfg=None,
                   verbose: bool = True):
    """Train one model per seed and wrap them in a SeedEnsemble.

    build_fn() must return a fresh, untrained model. Returns (ensemble, histories, infos).
    """
    from .utils import set_seed

    members, histories, infos = [], [], []
    for seed in seeds:
        set_seed(seed)
        model = build_fn()
        if verbose:
            print(f"\n=== seed {seed} ===")
        hist, info = train_model(model, X_tr, y_tr, X_va, y_va, device, train_cfg, verbose=verbose)
        info["seed"] = seed
        members.append(model)
        histories.append(hist)
        infos.append(info)
    return SeedEnsemble(members).to(device), histories, infos


def train_model(model, X_tr, y_tr, X_va, y_va, device, train_cfg: dict | None = None,
                verbose: bool = True):
    """Train with AdamW + OneCycleLR; keep the weights with the best val macro-F1.

    Returns (history dict, info dict). The model is left holding the best weights.
    """
    cfg = dict(C.TRAIN_CFG)
    if train_cfg:
        cfg.update(train_cfg)
    head = model.head_type
    model.to(device)

    Xt = torch.as_tensor(X_tr, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    Xv = torch.as_tensor(X_va, dtype=torch.float32, device=device)
    yv = torch.as_tensor(y_va, dtype=torch.long, device=device)
    w_class = torch.as_tensor(class_weights(y_tr), device=device)

    n, bs = len(Xt), cfg["batch_size"]
    steps_per_epoch = math.ceil(n / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], epochs=cfg["max_epochs"], steps_per_epoch=steps_per_epoch
    )

    history = {k: [] for k in
               ("epoch", "train_loss", "val_loss", "val_macro_f1", "val_qwk", "val_accuracy", "lr")}
    best_f1, best_state, best_epoch, wait = -1.0, None, 0, 0
    t0 = time.time()

    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        running, seen = 0.0, 0
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            if len(idx) < 2:  # BatchNorm needs > 1 sample
                continue
            logits = model(Xt[idx])
            loss = compute_loss(logits, yt[idx], head, w_class, cfg["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            running += loss.item() * len(idx)
            seen += len(idx)

        # ---- validation
        v_logits = get_logits(model, Xv)
        v_loss = compute_loss(v_logits, yv, head, w_class, cfg["label_smoothing"]).item()
        v_pred, v_proba = logits_to_outputs(v_logits, head)
        m = compute_metrics(y_va, v_pred.cpu().numpy())

        history["epoch"].append(epoch)
        history["train_loss"].append(running / max(seen, 1))
        history["val_loss"].append(v_loss)
        history["val_macro_f1"].append(m["macro_f1"])
        history["val_qwk"].append(m["qwk"])
        history["val_accuracy"].append(m["accuracy"])
        history["lr"].append(opt.param_groups[0]["lr"])

        if m["macro_f1"] > best_f1 + 1e-4:
            best_f1, best_epoch, wait = m["macro_f1"], epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            wait += 1

        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(f"ep {epoch:3d} | train {history['train_loss'][-1]:.4f} | val {v_loss:.4f} | "
                  f"F1 {m['macro_f1']:.4f} | QWK {m['qwk']:.4f} | acc {m['accuracy']:.4f} | "
                  f"best {best_f1:.4f}@{best_epoch}")
        if wait >= cfg["patience"]:
            if verbose:
                print(f"Early stopping at epoch {epoch} (no improvement for {cfg['patience']} epochs).")
            break

    model.load_state_dict(best_state)
    info = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "epochs_run": history["epoch"][-1],
        "train_time_sec": time.time() - t0,
        "train_cfg": cfg,
    }
    if verbose:
        print(f"Best val macro-F1 {best_f1:.4f} at epoch {best_epoch} "
              f"({info['train_time_sec']:.0f}s).")
    return history, info
