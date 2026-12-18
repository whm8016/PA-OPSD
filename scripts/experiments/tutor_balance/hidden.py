"""Launch Windows GPU workers silently using the native subprocess encoding."""
import os,sys,subprocess as sp
if __name__=='__main__':
    module,path=sys.argv[1:3]
    assert module in ('smoke','influence','evolve')
    with open(path+'.worker.log','x',encoding='utf8') as h:
        env=dict(os.environ,PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        cmd=[sys.executable,'-B','-X','utf8=0','-u','-m',__package__+'.'+module,*sys.argv[2:]]
        sys.exit(sp.run(cmd,env=env,stdout=h,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW).returncode)
