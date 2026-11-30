"""Run both security-level experiments against a single build of the flagship."""
import argparse
import pickle
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from exp_combo_methods import build_legs
from alloc_study import run as allocations
from sleeve_study import run as sleeves


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, help="Trusted local build_legs(books=True) cache")
    args = parser.parse_args()
    if args.cache is None:
        inputs = build_legs(books=True)
    else:
        with args.cache.open("rb") as source:
            inputs = pickle.load(source)
    allocations(*inputs)
    sleeves(*inputs)
