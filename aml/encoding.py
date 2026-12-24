"""Compact wire format: compressed numpy arrays, base64 encoded."""

from __future__ import annotations

import base64
import io

import numpy as np


def encode_graph(g: dict) -> str:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        n=np.int64(g["n"]),
        src=g["src"].astype(np.int32),
        dst=g["dst"].astype(np.int32),
        amt=g["amt"].astype(np.float32),
        ts=g["ts"].astype(np.int32),
    )
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_graph(s: str) -> dict:
    with np.load(io.BytesIO(base64.b64decode(s))) as z:
        return {"n": int(z["n"]), "src": z["src"], "dst": z["dst"], "amt": z["amt"], "ts": z["ts"]}


def encode_scores(scores: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, np.asarray(scores, dtype=np.float32), allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_scores(s: str | None, n: int) -> np.ndarray | None:
    """Returns None for anything malformed: wrong length, NaN/inf, not decodable."""
    if not s:
        return None
    try:
        arr = np.load(io.BytesIO(base64.b64decode(s)), allow_pickle=False)
    except Exception:
        return None
    if arr.ndim != 1 or arr.shape[0] != n or not np.all(np.isfinite(arr)):
        return None
    return arr.astype(np.float64)
