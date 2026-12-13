"""SASRec (Kang & McAuley, ICDM 2018): causal self-attention over a user's item sequence.

Trained with full softmax cross-entropy over the catalogue instead of the original
one-negative BCE, which is reported to be substantially stronger (Klenitskiy & Vasilev,
RecSys 2023). Small catalogue (~3.7k items) makes the full softmax cheap on CPU.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .base import CandidateGenerator

log = logging.getLogger(__name__)


class _Net(nn.Module):
    def __init__(self, n_items: int, max_len: int, dim: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)  # 0 = padding
        self.pos = nn.Embedding(max_len, dim)
        block = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.max_len = max_len
        nn.init.normal_(self.item.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        n = seq.shape[1]
        pos = torch.arange(n, device=seq.device).unsqueeze(0)
        pad = (seq > 0).unsqueeze(-1)
        # Zero padded slots instead of using a key-padding mask: with left padding and a
        # causal mask, fully-masked rows would otherwise produce NaNs.
        h = self.drop(self.item(seq) + self.pos(pos)) * pad
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=seq.device), 1)
        h = self.encoder(h, mask=causal)
        return self.norm(h) * pad

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return h @ self.item.weight[1:].T  # drop padding row -> item index space


class SASRec(CandidateGenerator):
    name = "sasrec"

    def __init__(self, max_len: int = 200, dim: int = 64, layers: int = 2, heads: int = 2,
                 dropout: float = 0.2, epochs: int = 40, batch_size: int = 128, lr: float = 1e-3,
                 seed: int = 42, threads: int = 4, patience: int = 5):
        self.cfg = dict(max_len=max_len, dim=dim, layers=layers, heads=heads, dropout=dropout)
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.seed, self.threads, self.patience = seed, threads, patience
        self.valid_fn = None  # optional callable(model) -> float, for early stopping

    # ---- data -------------------------------------------------------------------
    def _sequences(self, history: pd.DataFrame) -> np.ndarray:
        """Left-padded (n_users, max_len) array of item_index+1, most recent last."""
        L = self.cfg["max_len"]
        seqs = np.zeros((self.n_users, L), dtype=np.int64)
        h = history.sort_values(["u", "ts"], kind="stable")
        for u, items in h.groupby("u")["i"]:
            arr = items.to_numpy()[-L:] + 1
            seqs[u, L - len(arr):] = arr
        return seqs

    # ---- training ---------------------------------------------------------------
    def _fit(self, history: pd.DataFrame) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.set_num_threads(self.threads)
        self.seqs = self._sequences(history)
        self.net = _Net(self.n_items, **self.cfg)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, betas=(0.9, 0.98))
        data = torch.from_numpy(self.seqs)
        best, best_state, bad = -1.0, None, 0
        for epoch in range(self.epochs):
            self.net.train()
            t0, total, count = time.time(), 0.0, 0
            for idx in torch.randperm(len(data)).split(self.batch_size):
                batch = data[idx]
                inp, tgt = batch[:, :-1], batch[:, 1:]
                keep = (tgt > 0) & (inp > 0)
                if not keep.any():
                    continue
                h = self.net(inp)[keep]
                loss = nn.functional.cross_entropy(self.net.logits(h), tgt[keep] - 1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * int(keep.sum())
                count += int(keep.sum())
            msg = f"sasrec epoch {epoch + 1}: loss={total / max(count, 1):.4f} ({time.time() - t0:.0f}s)"
            if self.valid_fn is not None:
                score = self.valid_fn(self)
                msg += f" valid={score:.4f}"
                if score > best:
                    best, bad = score, 0
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
            log.info(msg)
            if self.valid_fn is not None and bad >= self.patience:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()

    def refresh(self, history: pd.DataFrame, n_users: int, n_items: int) -> "SASRec":
        """Feed the longer history through the already-trained network (no retraining)."""
        from ..data import to_csr

        self.seen = to_csr(history, n_users, n_items)
        self.seqs = self._sequences(history)
        return self

    @torch.no_grad()
    def score(self, users: np.ndarray) -> np.ndarray:
        self.net.eval()
        seq = torch.from_numpy(self.seqs[users])
        h = self.net(seq)[:, -1]
        return self.net.logits(h).numpy()
