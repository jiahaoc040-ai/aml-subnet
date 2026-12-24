"""Reference miner model and the cheating strategies used in the arena.

The generator is open source, so training on it is allowed and expected.
What the validator must prevent is scoring well *without* modelling the
flows, which the arena checks.
"""

from __future__ import annotations

import os
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .features import account_features, baselines
from .generator import generate

# Training seeds live far from anything a validator is likely to draw.
TRAIN_SEED_BASE = 10_000_000
MODEL_VERSION = 1


def train(n_graphs: int = 40, seed_base: int = TRAIN_SEED_BASE) -> HistGradientBoostingClassifier:
    X, y = [], []
    for i in range(n_graphs):
        g = generate(seed_base + i)
        X.append(account_features(g.public))
        y.append(g.labels)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=0)
    clf.fit(np.concatenate(X), np.concatenate(y))
    return clf


def load_or_train(path: str = "~/.aml_subnet/model.pkl", n_graphs: int = 40,
                  seed_base: int = TRAIN_SEED_BASE):
    path = os.path.expanduser(path)
    if seed_base != TRAIN_SEED_BASE:
        root, ext = os.path.splitext(path)
        path = f"{root}_{seed_base}{ext}"
    if os.path.exists(path):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if obj.get("version") == MODEL_VERSION and obj.get("seed_base") == seed_base:
            return obj["model"]
    clf = train(n_graphs, seed_base)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"version": MODEL_VERSION, "seed_base": seed_base, "model": clf}, f)
    return clf


STRATEGIES = ("honest", "noisy_copy", "all_same", "volume", "degree", "random")


def noisy_copy(scores: np.ndarray, rng: np.random.Generator, noise: float = 0.3) -> np.ndarray:
    """A model's answer disguised with noise: the attack that beat our earlier scoring."""
    z = np.log(scores + 1e-9) - np.log(1 - scores + 1e-9)
    return z + rng.normal(0, noise * z.std(), len(z))


def predict(strategy: str, g: dict, model=None, rng: np.random.Generator | None = None) -> np.ndarray:
    n = g["n"]
    if strategy == "honest":
        return model.predict_proba(account_features(g))[:, 1]
    if strategy == "noisy_copy":
        return noisy_copy(model.predict_proba(account_features(g))[:, 1], rng or np.random.default_rng())
    if strategy == "all_same":
        return np.ones(n)
    if strategy == "volume":
        return baselines(g)["total_amount"]
    if strategy == "degree":
        return baselines(g)["degree"]
    if strategy == "random":
        return (rng or np.random.default_rng()).random(n)
    raise ValueError(f"unknown strategy {strategy}")
