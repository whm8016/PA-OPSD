"""Independent offline state, no inference. Record the last progress, not an inferred score."""
from . import *
import sys,re,datetime
def snap(tag):
    root=R/tag
    root.mkdir()
    job=R/'local_fit01'
    rec=read(job/'launched.json')
    assert rec['sha']==sha(job/'send.tgz') and rec['remote']=='opsd-bupt/runs/adaptive_'+R.name+'/local_fit01'
    assert read(job/'device.json')['bind']==sha(job/'payload/bind.json')
    assert read(job/'payload/bind.json')['sha']==read(R/'local_smoke01/payload/bind.json')['sha']
    logs=rows(job/'polls.jsonl')
    lines(root/'polls.jsonl',logs)
    got=[x for x in logs if re.search('responses [0-9]+ ',x['reply'])]
    steps=[x for x in logs if 'joint 128 32' in x['reply']]
    assert steps and got
    summary=dict(uuid=UUID,remote=rec['remote'],sha=rec['sha'],steps=32,last_generation=max(int(v) for x in got for v in re.findall('responses ([0-9]+) ',x['reply'])),
                 last_progress=got[-1],last_connection=logs[-1],last_update=steps[-1],recovered=(job/'returned.json').exists(),
                 audited=(job/'verified.json').exists(),api=0,port=PORT)
    dump(root/'progress.json',summary)
    print(summary['last_generation'],summary['last_connection']['time'])
if __name__=='__main__':snap(sys.argv[1])
