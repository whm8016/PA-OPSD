"""Only the training payload uses this wrapper, before importing PyTorch."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

if __name__ == "__main__":
    from runner import execute

    execute()
