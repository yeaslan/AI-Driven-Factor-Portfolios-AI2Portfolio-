from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - torch optional in some envs
    torch = None


@dataclass
class SeedManager:
    seed: int = 42

    def apply(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        os.environ["PYTHONHASHSEED"] = str(self.seed)
        if torch is not None:
            torch.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)
            torch.backends.cudnn.deterministic = True  # type: ignore[attr-defined]
            torch.backends.cudnn.benchmark = False  # type: ignore[attr-defined]


def set_global_seed(seed: int) -> SeedManager:
    manager = SeedManager(seed)
    manager.apply()
    return manager
