"""Delegate to the tested single-stage, no-window launcher in this process only."""
import ctypes, sys
from importlib import import_module
from . import ROOT, DIR
from ..study_cards.step_state import __main__ as stages

def main():
    assert __debug__ and ROOT.is_dir() and len(sys.argv)>2
    if sys.argv[1]=='--child':
        assert sys.platform!='win32' or not ctypes.windll.kernel32.GetConsoleWindow()
        module,name,*args=sys.argv[2:]
        import_module('.'+module,__package__).run(ROOT/name,*args)
    else:
        stages.ROOT,stages.DIR,stages.__package__=ROOT,DIR,__package__
        sys.exit(stages.launch(*sys.argv[1:]))
if __name__=='__main__':main()
