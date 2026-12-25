"""Bounded idle-sleep request for an ongoing attended experiment. No power-plan changes."""
import time,ctypes,sys
from pathlib import Path

def main(out):
    root=out.parent
    set_state=ctypes.windll.kernel32.SetThreadExecutionState
    set_state.argtypes=[ctypes.c_uint32]
    set_state.restype=ctypes.c_uint32
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    start=time.monotonic()
    if not set_state(0x80000001):
        raise ctypes.WinError()
    try:
        print("active",time.time(),flush=True)
        while time.monotonic()-start<2*3600 and not (out/'done').exists():
            if (root/'recheck03/verified.json').exists():break
            time.sleep(12)
    finally:
        print("released",time.time(),int(set_state(0x80000000)),flush=True)

if __name__=='__main__':main(Path(sys.argv[1]))
