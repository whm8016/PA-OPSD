"""Flat-distribution entry point. Use the C runner's probe-only branch."""

import os

if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from runner import execute

    execute()
