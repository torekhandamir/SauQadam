"""Лёгкая 1D-CNN на окнах 64 × 91 (вход статьи Zenodo). Оценка клипа — среднее по окнам.

Статья (doi 10.1186/s12917-026-06102-6) закрыта логином Springer, точную архитектуру
взять неоткуда; это своя сеть того же класса: 4 свёртки, глобальный пулинг, ~80 тыс. весов.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

torch.set_num_threads(max(1, torch.get_num_threads()))


class GaitCNN(nn.Module):
    def __init__(self, c_in=91, w=64, drop=0.3):
        super().__init__()
        self.norm = nn.BatchNorm1d(c_in)
        self.body = nn.Sequential(
            nn.Conv1d(c_in, w, 5, padding=2), nn.BatchNorm1d(w), nn.ReLU(),
            nn.Conv1d(w, w, 5, padding=2), nn.BatchNorm1d(w), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.2),
            nn.Conv1d(w, 2 * w, 3, padding=1), nn.BatchNorm1d(2 * w), nn.ReLU(),
            nn.Conv1d(2 * w, 2 * w, 3, padding=1), nn.BatchNorm1d(2 * w), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(drop),
            nn.Linear(2 * w, 1))

    def forward(self, x):                     # x: (B, 64, 91)
        x = x.transpose(1, 2)
        return self.body(self.norm(x)).squeeze(1)


def _batches(n, bs, rng):
    idx = rng.permutation(n)
    return [idx[i:i + bs] for i in range(0, n, bs)]


def train_cnn(get_epoch, epochs=25, lr=1e-3, wd=1e-3, bs=128, seed=0):
    """get_epoch(e) -> (X (N,64,91), y (N,), w (N,)) — окна эпохи e (с аугментацией или без).

    w выравнивает вклад клипов разной длины; классы взвешены поровну.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GaitCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.BCEWithLogitsLoss(reduction="none")
    for e in range(epochs):
        X, y, w = get_epoch(e)
        pos = y.mean()
        cw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos)) * w
        cw = torch.tensor(cw / cw.mean(), dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        model.train()
        for b in _batches(len(yt), bs, rng):
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = (lossf(model(X[b]), yt[b]) * cw[b]).mean()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict_windows(model, X, bs=1024):
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(X[i:i + bs], dtype=np.float32)))).numpy()
           for i in range(0, len(X), bs)]
    return np.concatenate(out) if out else np.zeros(0)
