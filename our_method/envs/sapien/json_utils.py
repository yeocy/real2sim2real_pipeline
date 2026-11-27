"""JSON encoding for SAPIEN metadata and trajectory attributes."""

import json
from pathlib import Path

import numpy as np
import torch


class NumpyTorchEncoder(json.JSONEncoder):
    def default(self, value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, Path):
            return str(value)
        return super().default(value)
