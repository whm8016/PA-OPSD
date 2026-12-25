"""Exercise 140 rubric calls with a local in-memory response and disabled networking."""
from .common import *
import subprocess as sp
def run(out):
    assert not (SLOTS/'attempts').exists()
    for name in ('official_content.py','start_content.py'):
        shutil.copyfile(SRC/name,out/name)
    path=SRC/'official_content.py'
    snippet="""import sys,runpy,socket
from pathlib import Path
def deny(*args,**kwargs):raise RuntimeError('socket forbidden during dry run')
socket.socket.connect=deny
socket.create_connection=deny
sys.path.insert(0,str(Path(sys.argv[1]).parent))
sys.argv=[sys.argv[1],'test','offline']
runpy.run_path(sys.argv[0],run_name='__main__')
"""
    env={k:v for k,v in os.environ.items() if k not in ['BUPT_API_KEY','OPENAI_API_KEY','OPSD_EVAL_API_KEY']}
    proc=sp.run([sys.executable,'-B','-X','utf8','-c',snippet,str(path)],env=env,stdin=sp.DEVNULL,stdout=sp.PIPE,
        stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW)
    msg=proc.stdout.decode('utf8','replace')
    text(out/'dry.log',msg)
    print(msg[-600:]);assert proc.returncode==0 and '140 offline validations. API 0' in msg
    gold=rows(BUNDLE/'gold.jsonl')
    people=frozen()
    assert len(people)==len(gold)==140 and [a['id'] for a in people]==[b['_key'] for b in gold]
    dump(out/'samples.jsonl',[dict(u=t['u'],q=t['q'],dry=True) for t in people])
    obj=dict(n=140,api=0,source=sha(path),prompt=sha(BUNDLE/'upstream/compute_ai_tutor_eval_metrics.py'),
         helper=sha(BUNDLE/'upstream/openai_helper.py'),upstream=load(BUNDLE/'manifest.json')['upstream_commit'],
         gold=sha(BUNDLE/'gold.jsonl'),auth=sha(AUTH),caps=420,disabled=True)
    assert obj['upstream']==SOURCE_ID
    write(out/'verified.json',obj)
