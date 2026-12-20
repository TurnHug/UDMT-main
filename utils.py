import json
import math
import os
import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_json(path, payload):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def save_file_lists(path, labeled, unlabeled, seed, ratio):
    save_json(
        path,
        {
            "split_seed": seed,
            "labeled_ratio": ratio,
            "n_labeled": len(labeled),
            "n_unlabeled": len(unlabeled),
            "labeled": sorted(labeled),
            "unlabeled": sorted(unlabeled),
        },
    )


def sigmoid_rampup(current, rampup_length):
    if rampup_length <= 0:
        return 1.0
    current = max(0, min(current, rampup_length))
    phase = 1.0 - current / rampup_length
    return float(math.exp(-5.0 * phase * phase))
