"""Headless launcher for an independent stage with its own immutable log."""
import ctypes,sys,os,time,pathlib,runpy,traceback,json
out=pathlib.Path(sys.argv[1])
module=sys.argv[2]
args=sys.argv[3:]
with (out/'run.log').open('x',encoding='utf8',buffering=1) as f:
    sys.stdout=sys.stderr=f
    ret=1
    try:
        status={'module':module,'args':args,'pid':os.getpid(),'console':bool(ctypes.windll.kernel32.GetConsoleWindow()),'time':time.time()}
        (out/'launch.json').write_text(json.dumps(status),encoding='utf8')
        assert not status['console']
        sys.path.insert(0,str(pathlib.Path.cwd()))
        sys.argv=[module,str(out),*args]
        runpy.run_module(module,run_name='__main__')
        ret=0
    except BaseException:
        traceback.print_exc()
    finally:(out/'exit.txt').write_text(str(ret),encoding='utf8')
sys.exit(ret)
