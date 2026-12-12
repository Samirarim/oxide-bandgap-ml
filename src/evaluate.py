"""Cross-validation, metrics and plots shared by all notebooks."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

SEED = 42
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#191919"


def random_kfold(n_splits: int = 5) -> KFold:
    """Standard shuffled K-fold (the usual Matbench-style split)."""
    return KFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def group_kfold(n_splits: int = 5) -> GroupKFold:
    """K-fold where each group (here: a set of elements) is entirely in train OR test."""
    return GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


class FixedSplits:
    """Wraps a pre-computed list of (train_idx, test_idx) so every model sees exactly the same folds."""

    def __init__(self, splits):
        self.splits = [(np.asarray(tr), np.asarray(te)) for tr, te in splits]

    def split(self, X=None, y=None, groups=None):
        return iter(self.splits)

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(self.splits)


def run_cv(model, X, y, splitter, groups=None):
    """Fit a fresh copy of `model` on each training fold and score it on the held-out fold.

    Returns
      folds : DataFrame with one row per fold (MAE, R2, n_test)
      oof   : out-of-fold predictions, i.e. every sample predicted by a model that never saw it
    """
    X, y = np.asarray(X), np.asarray(y)
    oof = np.full(len(y), np.nan)
    rows = []
    for k, (tr, te) in enumerate(splitter.split(X, y, groups)):
        m = clone(model).fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
        rows.append({"fold": k, "n_test": len(te),
                     "MAE": mean_absolute_error(y[te], oof[te]),
                     "R2": r2_score(y[te], oof[te])})
    return pd.DataFrame(rows), oof


def summarize(folds: pd.DataFrame) -> dict:
    """Mean and standard deviation across folds, formatted as 'mean ± std'."""
    return {m: f"{folds[m].mean():.3f} ± {folds[m].std():.3f}" for m in ("MAE", "R2")}


def parity_plot(ax, y_true, y_pred, title, color=BLUE):
    """Predicted vs experimental. Points on the dashed diagonal are perfect predictions."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    lim = (min(y_true.min(), y_pred.min()) - 0.3, max(y_true.max(), y_pred.max()) + 0.3)
    ax.plot(lim, lim, ls="--", color=GREY, lw=1, zorder=1)
    ax.scatter(y_true, y_pred, s=9, alpha=0.35, color=color, edgecolors="none", zorder=2)
    mae, r2 = mean_absolute_error(y_true, y_pred), r2_score(y_true, y_pred)
    ax.text(0.04, 0.96, f"MAE = {mae:.3f} eV\nR² = {r2:.3f}\n(pooled out-of-fold)",
            transform=ax.transAxes, va="top", fontsize=9, color=INK)
    ax.set(xlim=lim, ylim=lim, xlabel="Experimental band gap (eV)", ylabel="Predicted band gap (eV)", title=title)
    ax.set_aspect("equal")
