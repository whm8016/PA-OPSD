"""Offline independent audit. Resolve exact request reuse in chronological order."""
import importlib.util
import sys
import numpy as np
from .night_report import O, D, GRADE, QUEUE, KEYS, budget, job_for, paired
from .run import rows, read, sha, dump
from ..dk_teacher128.grade import deck

def audit(root):
    sc,refs=deck.source()
    ref={x['_key']:x for x in refs}
    base=rows(D/'train02_retain_formal/result/generate/responses.jsonl')
    assert sha(D/'train03_full_formal/result/adapter/adapter_model.safetensors')==read(D/'train03_full_formal/verified.json')['sha']
    cfg=[read(p/'config.json') for p in (O/'score02',GRADE)]
    assert all(cfg[0][k]==cfg[1][k] for k in ('commit','sha','helper','gold','model','url','temperature','max_tokens'))
    memo={}; info={}; scores={}
    for arm in 'SCBADEFGH':
        job,state=job_for(arm)
        assert job and state=='已核验'
        if arm!='S':
            short=O/(f'queue01_{arm}_short' if arm in 'ABC' else read(QUEUE/(arm+'.done.json'))['short'])
            for run in [job,short]:
                spec=importlib.util.spec_from_file_location('paired_check',run/'payload/learn.py')
                m=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                if arm in 'DEFGH':
                    cue=importlib.util.spec_from_file_location('archived_cue',run/'payload/corrections.py')
                    m.corrections=importlib.util.module_from_spec(cue)
                    cue.loader.exec_module(m.corrections)
                proof=m.verify(run)
                assert proof==read(run/'verified.json')
                assert sha(run/'return.tgz')==read(run/'transfer.json')['sha']
            assert proof['step1']==read(job/'verified.json')['step1']
        raw=base if arm=='S' else rows(job/'result/responses.jsonl')
        assert len(raw)==140 and all(x['id']==y['id'] and x['prompt']==y['prompt'] for x,y in zip(raw,base,strict=True))
        info[arm]={'path':job.name,'n':len(raw)}
        if arm in 'GH':
            continue
        graded=rows(O/'score02/results.jsonl' if arm=='S' else GRADE/(arm+'.results.jsonl'))
        assert len(graded)==140
        vec=[]
        for r,y in zip(graded,raw,strict=True):
            assert r['id']==y['id'] and r['pred']==sc._norm_text(y['content']) and r['gold']==sc._norm_text(ref[y['id']]['content'])
            assert r['key']==r['result']['key']==deck.bind(sc,r['pred'],r['gold'])
            if r.get('reused'):
                assert memo[r['key']]==r['result']
            else:
                paths=sorted(((O/'score02' if arm=='S' else GRADE)/'calls').glob(r['slot']+'.*.score'))
                assert read(paths[-1])==r['result']
            memo[r['key']]=r['result']
            vec.append(np.mean([r['result']['scores'][k] for k in KEYS]))
        scores[arm]=vec
        info[arm].update(mean=float(np.mean(vec)),reused=sum(bool(r.get('reused')) for r in graded))
        print(arm,info[arm],flush=True)
    pairs={a+b:paired(scores[a],scores[b]) for a in 'ABCDEF' for b in 'SAB' if a!=b}
    dump(root/'verified.json',dict(runs=info,pairs=pairs,calls=budget(GRADE/'calls')[0]+budget(O/'score02/calls')[0]))

if __name__=='__main__':
    audit(O/sys.argv[1])
