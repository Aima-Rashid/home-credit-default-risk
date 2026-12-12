"""Small helpers that let each phase notebook hand its results to the next one."""
import json

import numpy as np

from src.preprocessing import ROOT

STAGES = ROOT / "outputs" / "stages"


def _plain(value):
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (tuple, set)):
        return list(value)
    return str(value)


def save_stage(name, data):
    STAGES.mkdir(parents=True, exist_ok=True)
    (STAGES / f"{name}.json").write_text(json.dumps(data, indent=2, default=_plain), encoding="utf-8")


def load_stage(name):
    path = STAGES / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} is missing. Run the earlier notebooks first.")
    return json.loads(path.read_text(encoding="utf-8"))
