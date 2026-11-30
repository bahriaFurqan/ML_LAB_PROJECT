"""Models written from scratch.

* ResidualMLP  - main neural network (PyTorch layers, random init, no
                 pre-training). Head = CORAL ordinal head or plain softmax.
* CORAL utils  - ordinal labels, probabilities and predictions.

CORAL (Cao, Mirjalili & Raschka, 2020) turns K ordered classes into K-1 binary
questions "is the class > k?". All K-1 questions share ONE weight vector and only
differ by their bias, which keeps the predicted probabilities rank-consistent:
P(y > 0) >= P(y > 1) >= P(y > 2).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import config as C


class ResidualBlock(nn.Module):
    """h -> h + Dropout(GELU(BN(Linear(h))))  (skip connection)."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.fc = nn.Linear(dim, dim)
        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.act(self.bn(self.fc(x))))


class PlainBlock(nn.Module):
    """Same layers WITHOUT the skip connection (used in the ablation study)."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.GELU(), nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CoralHead(nn.Module):
    """One shared weight vector + (K-1) independent biases -> K-1 logits."""

    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(num_classes - 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x) + self.bias  # (N, 1) + (K-1,) -> (N, K-1)


class ResidualMLP(nn.Module):
    """Input -> stem -> n residual blocks -> neck -> CORAL / softmax head."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int = C.NUM_CLASSES,
        hidden: int = 256,
        n_blocks: int = 3,
        neck: int = 128,
        dropout: float = 0.3,
        neck_dropout: float = 0.2,
        head: str = "coral",
        residual: bool = True,
    ):
        super().__init__()
        if head not in ("coral", "softmax"):
            raise ValueError("head must be 'coral' or 'softmax'")
        self.config = dict(
            in_dim=in_dim, num_classes=num_classes, hidden=hidden, n_blocks=n_blocks,
            neck=neck, dropout=dropout, neck_dropout=neck_dropout, head=head,
            residual=residual,
        )
        self.head_type = head
        self.num_classes = num_classes

        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout)
        )
        block = ResidualBlock if residual else PlainBlock
        self.blocks = nn.Sequential(*[block(hidden, dropout) for _ in range(n_blocks)])
        self.neck = nn.Sequential(nn.Linear(hidden, neck), nn.GELU(), nn.Dropout(neck_dropout))
        self.head = (
            CoralHead(neck, num_classes) if head == "coral" else nn.Linear(neck, num_classes)
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")  # He initialisation
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.neck(self.blocks(self.stem(x))))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(in_dim: int, model_cfg: dict | None = None) -> ResidualMLP:
    cfg = dict(C.MODEL_CFG)
    if model_cfg:
        cfg.update(model_cfg)
    return ResidualMLP(in_dim=in_dim, **cfg)


# ------------------------------------------------------------------ CORAL utils
def coral_levels(y: torch.Tensor, num_classes: int = C.NUM_CLASSES) -> torch.Tensor:
    """y=2 with K=4 -> [1, 1, 0]  (is y > 0? is y > 1? is y > 2?)."""
    thresholds = torch.arange(num_classes - 1, device=y.device)
    return (y.unsqueeze(1) > thresholds).float()


def coral_probs(logits: torch.Tensor) -> torch.Tensor:
    """K-1 cumulative logits -> K class probabilities.

    P(y = k) = P(y > k-1) - P(y > k), with P(y > -1) = 1 and P(y > K-1) = 0.
    """
    p_gt = torch.sigmoid(logits)
    n = logits.shape[0]
    ones = torch.ones(n, 1, device=logits.device)
    zeros = torch.zeros(n, 1, device=logits.device)
    cum = torch.cat([ones, p_gt, zeros], dim=1)
    probs = (cum[:, :-1] - cum[:, 1:]).clamp_min(0)
    return probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-12)


def coral_predict(logits: torch.Tensor) -> torch.Tensor:
    """Predicted class = number of thresholds with P(y > k) > 0.5."""
    return (torch.sigmoid(logits) > 0.5).sum(dim=1)


def logits_to_outputs(logits: torch.Tensor, head: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (predicted class, class probabilities) for either head."""
    if head == "coral":
        return coral_predict(logits), coral_probs(logits)
    probs = torch.softmax(logits, dim=1)
    return probs.argmax(dim=1), probs


def probs_to_pred(probs: torch.Tensor, head: str) -> torch.Tensor:
    """Class from (averaged) probabilities.

    CORAL: P(y > k) = 1 - cumulative sum; predict the number of P(y > k) > 0.5
    (same rule as a single CORAL model). Softmax: argmax.
    """
    if head == "coral":
        p_gt = 1 - torch.cumsum(probs, dim=1)[:, :-1]
        return (p_gt > 0.5).sum(dim=1)
    return probs.argmax(dim=1)


class SeedEnsemble(nn.Module):
    """Several ResidualMLPs (same architecture, different random seeds).

    Prediction = average of the members' class probabilities. Averaging reduces the
    variance caused by random initialisation and mini-batch order.
    """

    def __init__(self, members: list[ResidualMLP]):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.head_type = members[0].head_type
        self.config = members[0].config

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [logits_to_outputs(m(x), self.head_type)[1] for m in self.members]
        ).mean(dim=0)
