import sys

from . import launch

if sys.argv[1] == "prepare":
    from .prepare import prepare

    prepare()
else:
    launch(sys.argv[1], sys.argv[2:])
