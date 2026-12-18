"""Wait only on the verified worker. Require a finished run and independent checks before evaluation."""
import sys,ctypes,os
from ..tutor_admit.dk import main
from .report import run
def monitor(o,src,pid):
    kernel=ctypes.windll.kernel32
    assert not kernel.GetConsoleWindow()
    kernel.OpenProcess.restype=ctypes.c_void_p
    done=o.parent/src/'done.json'
    if not done.is_file():
        h=kernel.OpenProcess(0x00100000,False,int(pid))
        assert h
        try:
            print('waiting on',pid,flush=True)
            rv=kernel.WaitForSingleObject(ctypes.c_void_p(h),0xFFFFFFFF)
            assert rv==0
        finally:
            kernel.CloseHandle(ctypes.c_void_p(h))
    assert done.is_file() and not o.exists() and not (o.parent/'judge01').exists()
    run(o,src)
if __name__=='__main__':main(monitor)
