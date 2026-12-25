"""Config, seeding, logging helpers."""
import json, random
from pathlib import Path
import numpy as np
import yaml


def load_yaml(p):
    return yaml.safe_load(Path(p).read_text(encoding="utf-8"))


def save_json(obj, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def seed_all(seed: int):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))
