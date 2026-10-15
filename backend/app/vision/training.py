"""Training and held-out evaluation for the landmark classifier.

Input: labelled feature vectors (from the Teach page or scripts/prepare_dataset.py),
each with a pseudonymous ``signer`` group id. When two or more signers exist the
held-out split is signer-independent (no signer appears in both train and test).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import features as F

MIN_PER_CLASS = 4
MIN_CLASSES = 2
NOVELTY_REF_MAX = 6000


@dataclass
class Sample:
    label: str
    kind: str  # sequence | static
    vector: np.ndarray
    signer: str


class TrainingError(ValueError):
    pass


def _base():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))


class TemperatureScaledClassifier:
    """Multinomial logistic regression whose softmax temperature is fitted on
    out-of-fold predictions (signer-grouped folds when signers are known).
    Temperature scaling preserves the ranking and only calibrates confidence."""

    def __init__(self, temperature_folds: int = 3):
        self.folds = temperature_folds
        self.T = 1.0

    def fit(self, X, y, groups=None):
        y = np.asarray(y)
        self.model = _base().fit(X, y)
        self.classes_ = self.model.classes_
        n_groups = len(set(groups)) if groups is not None else 0
        if n_groups >= 2:
            splits = GroupKFold(n_splits=min(self.folds, n_groups)).split(X, y, groups)
        else:
            splits = StratifiedKFold(n_splits=self.folds, shuffle=True, random_state=0).split(X, y)
        logits, idx = [], []
        for tr, te in splits:
            if len(set(y[tr])) < len(self.classes_):
                continue
            m = _base().fit(X[tr], y[tr])
            logits.append(_logits(m, X[te]))
            idx.append(np.searchsorted(self.classes_, y[te]))
        if logits:
            L, Y = np.vstack(logits), np.concatenate(idx)
            temps = np.exp(np.linspace(np.log(0.05), np.log(20.0), 120))
            nll = [_nll(L / t, Y) for t in temps]
            self.T = float(temps[int(np.argmin(nll))])
        return self

    def predict_proba(self, X):
        z = _logits(self.model, X) / self.T
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)


def _logits(model, X) -> np.ndarray:
    d = model.decision_function(X)
    if d.ndim == 1:  # binary LR: softmax([0, z]) == sigmoid(z)
        d = np.column_stack([np.zeros_like(d), d])
    return d


def _nll(logits: np.ndarray, y: np.ndarray) -> float:
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def _make_model(min_count: int):
    if min_count >= 3:
        return TemperatureScaledClassifier(), True
    return _base(), False


def expected_calibration_error(proba: np.ndarray, y_idx: np.ndarray, bins: int = 10) -> float:
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y_idx[m]).mean() - conf[m].mean())
    return float(ece)


def _fit_head(X: np.ndarray, y: np.ndarray, labels: list[str], groups=None) -> dict:
    counts = {lbl: int((y == lbl).sum()) for lbl in labels}
    model, calibrated = _make_model(min(counts.values()))
    if calibrated:
        model.fit(X, y, groups=groups)
    else:
        model.fit(X, y)
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    # Novelty reference set: large public datasets are subsampled (stratified by label)
    # so the saved model and the distance computations stay small.
    if len(Z) > NOVELTY_REF_MAX:
        keep = np.sort(np.concatenate([
            np.flatnonzero(y == lbl)[:: max(1, int(np.ceil(len(Z) / NOVELTY_REF_MAX)))] for lbl in labels
        ]))
        Z = Z[keep]
    # typical nearest-neighbour spacing between reference samples (leave-self-out)
    nn = _nn_dist(Z, Z, exclude_self=True)
    return {
        "model": model,
        "labels": [str(c) for c in model.classes_],
        "calibrated": calibrated,
        "scaler_mean": scaler.mean_,
        "scaler_scale": np.where(scaler.scale_ == 0, 1.0, scaler.scale_),
        "train_z": Z.astype(np.float32),
        "nn_median": float(np.median(nn[np.isfinite(nn)])) if np.isfinite(nn).any() else 0.0,
        "counts": counts,
        "temperature": getattr(model, "T", None),
    }


def _held_out(X, y, groups, labels, seed=0) -> dict:
    n_groups = len(set(groups))
    if n_groups >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.34 if n_groups >= 3 else 0.5, random_state=seed)
        tr, te = next(splitter.split(X, y, groups))
        split = "signer_independent"
    else:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        tr, te = next(splitter.split(X, y))
        split = "random_stratified_single_signer"
    if len(set(y[tr])) < len(labels):
        return {"split": split, "skipped": "held-out split would drop a class from training"}
    head = _fit_head(X[tr], y[tr], labels, np.asarray(groups)[tr] if n_groups >= 2 else None)
    novelty_ratio = _novelty_ratio(head, X[te])
    proba = head["model"].predict_proba(X[te])
    order = head["labels"]
    y_idx = np.array([order.index(v) for v in y[te]])
    pred = np.array(order)[proba.argmax(axis=1)]
    return {
        "split": split,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "test_signers": sorted(set(np.asarray(groups)[te].tolist())) if n_groups >= 2 else None,
        "top1_accuracy": round(float(accuracy_score(y[te], pred)), 4),
        "top3_accuracy": round(float(np.mean([yi in np.argsort(p)[::-1][:3] for yi, p in zip(y_idx, proba)])), 4),
        "ece": round(expected_calibration_error(proba, y_idx), 4),
        "novelty_ratio_p95": round(novelty_ratio, 4),
    }


def _novelty_ratio(head: dict, X_test: np.ndarray) -> float:
    """95th percentile of held-out nearest-neighbour distances, in units of the training
    set's own nearest-neighbour spacing. Used to scale the novelty score."""
    Z = (X_test - head["scaler_mean"]) / head["scaler_scale"]
    d = _nn_dist(Z, head["train_z"].astype(np.float64))
    return float(np.percentile(d, 95) / head["nn_median"]) if head["nn_median"] > 0 else 3.0


def _nn_dist(A: np.ndarray, B: np.ndarray, exclude_self: bool = False, chunk: int = 1024) -> np.ndarray:
    """Distance from each row of A to its nearest row of B, computed in chunks to bound memory."""
    sq_b = (B ** 2).sum(axis=1)
    out = np.empty(len(A))
    for s in range(0, len(A), chunk):
        a = A[s : s + chunk]
        d2 = np.maximum((a ** 2).sum(axis=1)[:, None] + sq_b[None, :] - 2.0 * a @ B.T, 0.0)
        if exclude_self:
            d2[np.arange(len(a)), np.arange(s, s + len(a))] = np.inf
        out[s : s + chunk] = np.sqrt(d2.min(axis=1))
    return out


def train_bundle(samples: list[Sample], data_source: str, version_prefix: str = "lmc") -> dict:
    heads = {}
    report = {}
    for kind in ("sequence", "static"):
        ks = [s for s in samples if s.kind == kind]
        if not ks:
            continue
        labels = sorted({s.label for s in ks})
        counts = {lbl: sum(1 for s in ks if s.label == lbl) for lbl in labels}
        usable = [lbl for lbl, c in counts.items() if c >= MIN_PER_CLASS]
        if len(usable) < MIN_CLASSES:
            report[kind] = {"skipped": f"need >= {MIN_CLASSES} signs with >= {MIN_PER_CLASS} samples each", "counts": counts}
            continue
        ks = [s for s in ks if s.label in usable]
        X = np.stack([s.vector for s in ks])
        y = np.array([s.label for s in ks])
        groups = [s.signer for s in ks]
        metrics = _held_out(X, y, groups, usable)
        head = _fit_head(X, y, usable, groups if len(set(groups)) >= 2 else None)
        head["metrics"] = metrics
        # novelty = NN distance / (typical held-out NN distance); > 1 means more unusual than 95% of
        # held-out in-vocabulary examples. Without a held-out estimate, assume 3x training spacing.
        ratio = metrics.get("novelty_ratio_p95") or 3.0
        head["novelty_scale"] = head["nn_median"] * ratio
        heads[kind] = head
        report[kind] = {"counts": head["counts"], "calibrated": head["calibrated"], "held_out": metrics}
    if not heads:
        raise TrainingError("Not enough labelled samples to train any head. " + str(report))
    ts = datetime.now(timezone.utc)
    return {
        "version": f"{version_prefix}-{ts.strftime('%Y%m%d%H%M%S')}",
        "trained_at": ts.isoformat(timespec="seconds"),
        "feature_version": F.FEATURE_VERSION,
        "data_source": data_source,
        "heads": heads,
        "report": report,
    }
