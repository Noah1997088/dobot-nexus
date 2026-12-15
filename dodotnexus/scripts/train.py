from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.config import load_config
from core.experiment import Experiment
from core.import_utils import import_from_string


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.train_config, args.overrides)
    exp = Experiment.from_config(cfg, mode="train")
    train_fn = import_from_string(cfg.entrypoints.train)
    train_fn(cfg, exp)


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_config", required=True)
    parser.add_argument("overrides", nargs="*")
    return parser.parse_args()


if __name__ == "__main__":
    main()
