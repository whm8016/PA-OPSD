"""Create the repeated-ordinary-examples control panel from existing unlabelled evaluation calls."""
from pathlib import Path
import sys
from .prepare import save,sha


def main(p,t):
    t.mkdir()
    for f in (p/'eval01').glob('*.json'):
        if f.stem!='manifest':
            (t/f.name).write_bytes(f.read_bytes())
    for f in (p/'data01/packet').glob("*.json"):
        if f.stem.startswith(("round","probe")):
            (t/f.name).write_bytes(f.read_bytes())
    save(t/'manifest.json',dict(files={f.name:sha(f) for f in t.glob('*.json')}))


if __name__=="__main__":
    p=Path(sys.argv[1])
    main(p,p/sys.argv[2])
