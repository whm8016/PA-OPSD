"""Archive a fresh, hidden, offline stage, including failures."""
from ...study_cards.step_state import __main__ as runner
from . import ROOT, DIR
import sys, ctypes, importlib, shutil, re, os

if __name__=="__main__":
    if sys.argv[1]=="--child":
        assert __debug__ and (sys.platform!="win32" or not ctypes.windll.kernel32.GetConsoleWindow())
        m,name,*args=sys.argv[2:]
        assert re.fullmatch("[a-z_]+",m) and re.fullmatch("[a-z0-9_]+",name)
        importlib.import_module("."+m,__package__).run(ROOT/name,*args)
    else:
        assert __debug__ and shutil.disk_usage(ROOT.resolve()).free>3*2**30
        runner.ROOT,runner.DIR,runner.__package__=ROOT,DIR,__package__
        os.environ['TUTOR_CLAIMS_PORT']='21647'
        sys.exit(runner.launch(*sys.argv[1:]))
