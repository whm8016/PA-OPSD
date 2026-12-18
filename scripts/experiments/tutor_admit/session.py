"""Persistent remote feedback loop. Only the next signed panel crosses the round boundary."""
from pathlib import Path
import os,sys,time,traceback,gc
import worker
from task import read,write,digest
import engine as e
import torch
def renew():
    # Same 7B resident, same start, explicit loading of each arm by the unchanged worker.
    assert digest(e.START/e.W)==e.WEIGHT
    e.net.zero_grad(set_to_none=True)
    e.restore(e.START)
    torch.manual_seed(e.SEED)
    m=read(e.D/'manifest.json');f=Path('../cycle01/result/config.json')
    assert m['parent']==e.WEIGHT and m['seed']==e.SEED and m['stage']==sys.argv[1]
    z=read(f)
    assert m['plan']==z['plan'] and m['lr']==z['lr'] and z['code'][0]==digest(Path('engine.py'))
    e.O.mkdir()
    write(e.O/'config.json',dict(z,input=digest(e.D/'manifest.json'),stage=sys.argv[1],resident_from='cycle01'))
    torch.cuda.reset_peak_memory_stats()
def run():
    top=Path.cwd().parent
    assert Path.cwd().name=='cycle01' and __debug__
    for r in range(1,4):
        stage='cycle%02d'%r;folder=top/stage
        if r>1:
            ready=folder/'accepted'
            for j in range(450):
                if ready.is_file():break
                if (top/'cycle01'/'stop_series').is_file():return
                time.sleep(2)
            else:raise RuntimeError('No verified input within 15 min; closing the session')
            assert ready.read_text().strip()==digest(folder/'panel/manifest.json')
            os.chdir(folder)
            with open('run.log','a',encoding='utf8') as dst:
                os.dup2(dst.fileno(),1);os.dup2(dst.fileno(),2)
            e.load=renew
        rc=1
        try:
            for f in ['task.py','engine.py','learn.py','worker.py','plan.md','session.py']:
                assert digest(f)==digest(top/'cycle01'/f)
            sys.argv[1]=stage
            assert read(e.D/'manifest.json')['round']==r
            print('ROUND',stage,time.time(),os.getpid(),digest('session.py'),flush=True)
            worker.run()
            e.net.zero_grad(set_to_none=True)
            gc.collect();torch.cuda.empty_cache()
            print('COMPLETE',stage,time.time(),flush=True)
            rc=0
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            sys.stdout.flush();sys.stderr.flush()
            Path('rc.partial').write_text(str(rc)+chr(10))
            Path('rc.partial').rename('exitcode')
if __name__=='__main__':run()
