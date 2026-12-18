"""Run the unchanged conflict treatment on the prespecified third seed."""
from argparse import ArgumentParser
from pathlib import Path
from .conflict import run

if __name__ == "__main__":
    parser = ArgumentParser()
    for key in ("model", "parent", "pin", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--mode", choices=["smoke", "formal"], required=True)
    parser.add_argument("--arm", choices=["project2718"], required=True)
    run(parser.parse_args())
