from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def derive_example_seed(run_seed: int, file_id: str, corruption: str, severity: int) -> int:
    h = hashlib.sha256(f"{run_seed}:{file_id}:{corruption}:{severity}".encode()).digest()
    return int.from_bytes(h[:8], "big") % (2**31 - 1)
