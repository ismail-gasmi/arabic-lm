"""Audit tests: the arm config's seed must actually be used (no torch needed).

Regression for rp_pooled_tree_s42: its config says "seed": 42, but train.py used
only --seed (default 13), so the "second seed" run repeated seed 13 exactly.
"""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lm.run_config import DEFAULT_SEED, SeedConflictError, resolve_seed

CONFIGS = SRC_DIR / "lm" / "configs"


def _raises(fn):
    try:
        fn()
    except SeedConflictError:
        return True
    return False


def test_config_seed_is_used_when_no_cli_seed():
    assert resolve_seed(None, {"arm": "x", "seed": 42}) == 42


def test_cli_seed_used_when_config_has_none():
    assert resolve_seed(7, {"arm": "x"}) == 7


def test_default_when_neither_given():
    assert resolve_seed(None, {"arm": "x"}) == DEFAULT_SEED == 13


def test_conflict_between_cli_and_config_raises():
    assert _raises(lambda: resolve_seed(13, {"arm": "x", "seed": 42}))


def test_arm_name_suffix_must_match_seed():
    assert _raises(lambda: resolve_seed(13, {"arm": "rp_pooled_tree_s42"}))
    assert resolve_seed(None, {"arm": "rp_pooled_tree_s42", "seed": 42}) == 42


def test_the_s42_config_from_task07_now_resolves_to_42():
    import json

    with open(CONFIGS / "rp_pooled_tree_s42.json", encoding="utf-8") as f:
        cfg = json.load(f)
    # Before the fix this run silently used 13.
    assert resolve_seed(None, cfg) == 42


def test_every_committed_config_resolves_without_conflict():
    import json

    for path in sorted(CONFIGS.glob("*.json")):
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        resolve_seed(None, cfg)  # must not raise
