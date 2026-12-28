"""Small shared helpers: seeding, JSON I/O, parameter counting, naming."""
from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch. cudnn.benchmark stays on unless deterministic."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """DataLoader worker seeding (each worker gets a distinct, reproducible stream)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def count_params(module: torch.nn.Module) -> int:
    """Trainable parameters. Identical to all parameters for every model here except G-CASCADE, whose graph
    blocks hold fixed relative-position tables as parameters with requires_grad=False (4.3 M at 256 x 256)."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def short_encoder(name: str) -> str:
    """'tu-pvt_v2_b2' -> 'pvtv2b2', 'mit_b2' -> 'mitb2' (used in run names)."""
    name = name.replace("tu-", "")
    return re.sub(r"[^a-z0-9]", "", name.lower())


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0
