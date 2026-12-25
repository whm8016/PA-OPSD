import sys

from . import build, launch

if sys.argv[1] == "build":
    build()
else:
    launch(sys.argv[1], sys.argv[2:])
