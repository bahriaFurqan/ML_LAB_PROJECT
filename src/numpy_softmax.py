"""Multinomial logistic (softmax) regression implemented from scratch in NumPy.

Model:     P = softmax(X W + b)
Loss:      L = -(1/sum w) * sum_i w_i * log P[i, y_i]  +  (l2 / 2) * ||W||^2
Gradient:  dL/dW = X^T G + l2 * W,   dL/db = sum_i G_i,
           where G = w * (P - Y) / sum w   (Y = one-hot labels, w = class weights)
Optimiser: mini-batch gradient descent.
"""
from __future__ import annotations

import numpy as np

from . import config as C


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)  # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class SoftmaxRegressionNP:
    def __init__(
        self,
        lr: float = 0.3,
        epochs: int = 100,
        l2: float = 1e-4,
        batch_size: int = 2048,
        balanced: bool = True,
        num_classes: int = C.NUM_CLASSES,
        seed: int = C.SEED,
        verbose: bool = False,
    ):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.batch_size, self.balanced = batch_size, balanced
        self.num_classes, self.seed, self.verbose = num_classes, seed, verbose

    def _sample_weights(self, y: np.ndarray) -> np.ndarray:
        if not self.balanced:
            return np.ones(len(y))
        counts = np.bincount(y, minlength=self.num_classes)
        class_w = len(y) / (self.num_classes * np.maximum(counts, 1))
        return class_w[y]

    def _loss(self, X, y, w) -> float:
        p = softmax(X @ self.W + self.b)
        nll = -np.log(p[np.arange(len(y)), y] + 1e-12)
        return float((w * nll).sum() / w.sum() + 0.5 * self.l2 * (self.W ** 2).sum())

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SoftmaxRegressionNP":
        rng = np.random.default_rng(self.seed)
        X = X.astype(np.float64)
        n, d = X.shape
        K = self.num_classes
        self.W = rng.normal(0.0, 0.01, size=(d, K))
        self.b = np.zeros(K)
        Y = np.eye(K)[y]
        w = self._sample_weights(y)
        self.loss_history = []

        for epoch in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                Xb, Yb, wb = X[idx], Y[idx], w[idx]
                P = softmax(Xb @ self.W + self.b)
                G = (P - Yb) * wb[:, None] / wb.sum()
                self.W -= self.lr * (Xb.T @ G + self.l2 * self.W)
                self.b -= self.lr * G.sum(axis=0)
            self.loss_history.append(self._loss(X, y, w))
            if self.verbose and (epoch + 1) % 10 == 0:
                print(f"epoch {epoch + 1:4d}  loss {self.loss_history[-1]:.4f}")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(X.astype(np.float64) @ self.W + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
