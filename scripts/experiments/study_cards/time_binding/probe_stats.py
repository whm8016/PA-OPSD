"""Compare delayed cards against actual and translated calendars, by current question."""
from .pack import *
from ..math_weight.pack import verify
from ..lesson_rank.pack import FOLDERS
from ...tutor_repair.task import status
VIEWS=KEYS

def describe(v,qs):
    a=np.array(v,dtype=float)
    rng=np.random.default_rng(1216)
    r=dict(mean=a.mean().item(),pos=int((a>0).sum()),neg=int((a<0).sum()))
    for label,g in [('student',list(range(len(a)))),('question',qs)]:
        keys=sorted(set(g))
        n=np.array([g.count(k) for k in keys])
        t=np.array([sum(x for x,k in zip(a,g) if k==l) for l in keys])
        i=rng.integers(0,len(keys),size=(20000,len(keys)))
        r[label]=np.quantile(t[i].sum(1)/n[i].sum(1),[.025,.975]).tolist()
    return r

import math
import numpy as np
def run(out,stage):
    out.mkdir()
    panel=BASE/'probe_panel01';o=BASE/stage/'result'
    receipt=load(o.parent/'returned.json')
    assert receipt['rc']=='0' and receipt['sha']==sha(o.parent/'return.tar')
    done=verify(o)
    m=load(panel/'manifest.json');cfg=load(o/'config.json')
    assert done['entry']==sha(Path(__file__).with_name('time_probe.py'))
    assert done['inputs']==cfg['input']==sha(panel/'manifest.json') and cfg['plan']==m['plan']==sha(BASE/'探针预案.md')
    assert cfg['dev']==16 and cfg['views']==4 and cfg['prefix']==3 and done['updates']==0
    assert cfg['code'][0]==sha(o.parent/'engine.py') and cfg['parent']==m['models']['uniform']['sha']
    assert all(sha(panel/k)==v for k,v in m['files'].items())
    cards={k:read(panel/(k+'.jsonl')) for k in VIEWS}
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    original=cards['original']
    for k in VIEWS:
        for x,v in zip(original,cards[k],strict=True):
            assert alter(x,k,tok)==v and prompt(tok,v['public'])==v['prompt']
    qs=[x['q'] for x in original]
    assert len(qs)==26
    result={};changes={}
    for path in FOLDERS[:2]:
        arm=path.name
        previous=path/'generate/responses.jsonl'
        assert sha(previous)==m['models'][arm]['raw']
        data={};free={}
        for k in VIEWS:
            data[k]=read(o/(arm+'_'+k+'.jsonl'))
            for x,t in zip(cards[k],data[k],strict=True):
                assert (x['id'],x['j'],x['q'],len(x['prompt'])+3)==(t['id'],t['j'],t['q'],t['n'])
                assert math.isclose(t['gap'],t['just']-t['past'],abs_tol=1e-6)
                for key,z in [('just','prob'),('past','p_past')]:
                    assert math.isclose(math.exp(t[key]-t['logsum']),t[z],rel_tol=2e-5)
            if k in VIEWS:
                free[k]=read(o/(arm+'_free_'+k+'.jsonl'))
                for x,v in zip(cards[k],free[k],strict=True):
                    assert (x['id'],x['prompt'],x['prediction'])==(v['id'],v['prompt'],v['prediction'])
                    assert tok.decode(v['tokens'])==v['content'] and len(v['tokens'])<=16
        paired=[]
        for j,(x,t) in enumerate(zip(original,[read(previous)[x['j']] for x in original],strict=True)):
            assert x['id']==t['id'] and x['prompt']==t['prompt']
            y=dict(strict=x['strict'],near=x['near'],number=x['j']+1,id=x['id'],q=x['q'],old=t['tokens'][:16]==free['original'][j]['tokens'])
            for k in VIEWS:
                y[k]=dict(data[k][j])
                if k in free:
                    r=free[k][j]
                    new=r['tokens']
                    info=status(cards[k][j],r['content'])
                    assert all(r[key]==val for key,val in info.items())
                    y[k].update(hit=info['hit'],first=info['first'],joint=info['hit'] and new[:4]==[30709,101181,3837,105189])
                    y[k].update(text=r['content'],open=new[:4]==[30709,101181,3837,105189],word='刚才' in r['content'],
                               follows=new[:3]==[30709,101181,3837],match=new[3:4]==[data[k][j]['argmax']])
            paired.append(y)
        write(out/(arm+'.jsonl'),paired)
        for tag,ps in [('strict',[u for u in paired if u['strict']]),('all',paired)]:
            qa=[u['q'] for u in ps]
            a=dict(n=len(ps),questions=len(set(qa)),old=sum(t['old'] for t in ps),main={},counts={})
            def pairs(t):
                return [(t[k],t[l]) if t['near'] else (t[l],t[k]) for k,l in [('original','swap'),('mirror','both')]]
            for field in ['prob','gap','hit','joint','open']:
                mat=np.array([[p[field]-v[field] for p,v in pairs(t)] for t in ps])
                a['main'][field]=dict(**describe(mat.mean(1),qa),order=mat.mean(0).tolist())
                a['counts'][field]=[float(np.sum([row[j][field] for t in ps for row in pairs(t)])) for j in (0,1)]
            succ=[[p['joint'] and v['hit'] and not v['open'] for p,v in pairs(t)] for t in ps]
            a.update(success=int(np.sum(succ)),both=sum(all(x) for x in succ),same=sum(all(p['hit'] and v['hit'] for p,v in pairs(t)) for t in ps))
            result[arm+'_'+tag]=a
            print(arm,tag,a['old'],a['main']['prob'],a['counts']['joint'],a['success'],a['both'])
    save(out/'summary.json',result)
    save(out/'done.json',dict(source=sha(o/'done.json'),entry=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
