"""Reuse the exact frozen readout in a separate process with a new input directory."""
from .panel import BASE,sys,Path,sha,save
from ..dual_transfer import readout as old
if __name__=='__main__':
    assert __debug__
    base=BASE if len(sys.argv)==2 else BASE/sys.argv[2]
    old.BASE=base
    with old.torch.inference_mode():old.run(base/sys.argv[1],'math')
    save(base/(sys.argv[1]+'.source.json'),dict(wrapper=sha(Path(__file__)),readout=sha(Path(old.__file__))))
