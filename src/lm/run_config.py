"""Run-configuration helpers that don't need torch (audit fix, Nov 2026).

Bug fixed: `train.py` used only the `--seed` command-line flag (default 13) and
ignored the `"seed"` field in the arm's config JSON. So `rp_pooled_tree_s42.json`
(`"seed": 42`) actually trained with seed 13 and reproduced the s13 run to 4
decimals. Reports called that "zero seed variance"; it was the same seed twice.

Rules now:
- CLI `--seed` and config `"seed"` both given and different -> error (no silent pick).
- Only one given -> use it. Neither -> 13 (the old default).
- An arm name ending in `_s<digits>` must match the seed actually used.
"""

import re
from typing import Any, Dict, Optional

DEFAULT_SEED = 13
_ARM_SEED_RE = re.compile(r"_s(\d+)$")


class SeedConflictError(ValueError):
    """Raised when the CLI seed, the config seed, or the arm name disagree."""


def resolve_seed(cli_seed: Optional[int], cfg: Dict[str, Any]) -> int:
    """Return the seed to use. Raise SeedConflictError if sources disagree."""
    cfg_seed = cfg.get("seed")
    if cfg_seed is not None:
        cfg_seed = int(cfg_seed)

    if cli_seed is not None and cfg_seed is not None and int(cli_seed) != cfg_seed:
        raise SeedConflictError(
            f"--seed {cli_seed} disagrees with config seed {cfg_seed}; "
            "remove one or make them equal."
        )

    if cli_seed is not None:
        seed = int(cli_seed)
    elif cfg_seed is not None:
        seed = cfg_seed
    else:
        seed = DEFAULT_SEED

    arm = str(cfg.get("arm", ""))
    m = _ARM_SEED_RE.search(arm)
    if m and int(m.group(1)) != seed:
        raise SeedConflictError(
            f"arm name '{arm}' says seed {m.group(1)} but the run would use seed {seed}."
        )
    return seed


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy (if installed) and torch (if installed)."""
    import random

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
