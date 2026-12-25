"""Serial probes with the same checked transport, one process per GPU.

Bridge binds the device guard by compiling ship.launch once. Installing it
a second time would try to inspect generated code. Keep the run() entry
points and all their per-job, per-device and short-batch checks unchanged.
"""
import re
import sys
from unittest.mock import patch
from functools import lru_cache

from . import DEVICES, R, hidden

PORT = 21592


def serial(module, jobs):
    original = module.connect

    @lru_cache(maxsize=1)
    def session(root, port, uuid):
        assert (root, port, uuid) == (R, PORT, DEVICES[PORT])
        return original(root, port, uuid)

    assert jobs and len(jobs) == len({j[0] for j in jobs})
    with patch.object(module, 'connect', session):
        for job in jobs:
            module.run(*job)
    assert session.cache_info().misses == 1


def main(kind, *args):
    hidden()
    if kind == 'probe':
        from . import probe
        assert args and all(re.fullmatch(r'(?:probe|focus)_(?:smoke|fit)\d{2}', n) for n in args)
        serial(probe, [(n,) for n in args])
    elif kind == 'recall':
        from . import recall
        short, full, *arms = args
        assert re.fullmatch(r'recall_smoke\d{2}', short)
        assert full == short.replace('_smoke', '_fit') and arms
        serial(recall, [(short, arms), (full, arms)])
    else:
        raise ValueError(kind)


if __name__ == '__main__':
    main(*sys.argv[1:])
