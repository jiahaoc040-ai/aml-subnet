"""Learned detector: gradient-boosted trees on account features.

Train once with `python learned_miner_logic.py train`, which saves model.joblib.
A miner is free to train on as many generated rounds as it likes. The generator draws
fresh seeds, ids, sizes, speeds and money scales every round, and validators can use
private knob ranges, so the model has to learn the patterns rather than this file's constants.
Set AML_MODEL to load a different model file.
"""
import os
import sys
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from features import account_features
from generator import generate_round

MODEL_PATH = Path(os.getenv("AML_MODEL", Path(__file__).with_name("model.joblib")))
_model = None


def train(rounds: int = 120, seed0: int = 10_000_000):
    Xs, ys = [], []
    rng = np.random.default_rng(seed0)
    for r in range(rounds):
        graph, labels = generate_round(seed=seed0 + r, difficulty=float(rng.uniform(0, 1)))
        Xs.append(account_features(graph))
        ys.append(np.array([a in labels for a in graph["accounts"]], dtype=np.int8))
        if (r + 1) % 20 == 0:
            print(f"  built {r + 1}/{rounds} training rounds", flush=True)
    X, y = np.vstack(Xs), np.concatenate(ys)
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, class_weight="balanced", random_state=0
    )
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)
    print(f"saved {MODEL_PATH.name}: {X.shape[0]} accounts, {int(y.sum())} illicit")


def detect(graph: dict) -> Dict[str, float]:
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    p = _model.predict_proba(account_features(graph))[:, 1]
    return {a: float(p[i]) for i, a in enumerate(graph["accounts"])}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 120)
