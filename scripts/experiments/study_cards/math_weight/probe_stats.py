"""Compare delayed cards against actual and translated calendars, by current question."""
from .clock_panel import *
from .mechanism import stats
import math
import numpy as np
def run(out,stage):
    out.mkdir()
    panel=BASE/'clockpanel01';o=BASE/stage/'result'
    receipt=load(o.parent/'returned.json')
    assert receipt['rc']=='0' and receipt['sha']==sha(o.parent/'return.tar')
    done=verify(o)
    m=load(panel/'manifest.json');cfg=load(o/'config.json')
    assert done['entry']==sha(Path(__file__).with_name('time_probe.py'))
    assert done['inputs']==cfg['input']==sha(panel/'manifest.json') and cfg['plan']==m['plan']==sha(BASE/'时间干预约定.md')
    assert cfg['dev']==16 and cfg['views']==5 and cfg['prefix']==3 and done['updates']==0
    assert cfg['code'][0]==sha(o.parent/'engine.py') and cfg['parent']==m['models']['uniform']['sha']
    assert all(sha(panel/k)==v for k,v in m['files'].items())
    cards={k:read(panel/(k+'.jsonl')) for k in VIEWS}
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    original=cards['original']
    for k in VIEWS:
        for x,v in zip(original,cards[k],strict=True):
            assert alter(x,k)==v['public'] and prompt(tok,v['public'])==v['prompt']
    qs=[x['q'] for x in original]
    assert len(qs)==140 and len(set(qs))==92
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
            if k in ('original','delay'):
                free[k]=read(o/(arm+'_free_'+k+'.jsonl'))
                for x,v in zip(cards[k],free[k],strict=True):
                    assert (x['id'],x['prompt'],x['prediction'])==(v['id'],v['prompt'],v['prediction'])
                    assert tok.decode(v['tokens'])==v['content'] and len(v['tokens'])<=16
        paired=[]
        for j,(x,t) in enumerate(zip(original,read(previous),strict=True)):
            assert x['id']==t['id'] and x['prompt']==t['prompt']
            y=dict(j=j+1,id=x['id'],q=x['q'],old=t['tokens'][:16]==free['original'][j]['tokens'])
            for k in VIEWS:
                y[k]=dict(data[k][j])
                if k in free:
                    r=free[k][j]
                    new=r['tokens']
                    y[k].update(text=r['content'],open=new[:4]==[30709,101181,3837,105189],word='刚才' in r['content'],
                               follows=new[:3]==[30709,101181,3837],match=new[3:4]==[data[k][j]['argmax']])
            paired.append(y)
        write(out/(arm+'.jsonl'),paired)
        summary=dict(same16=sum(t['old'] for t in paired),opening={})
        for k in free:
            vals=[t[k] for t in paired]
            summary['opening'][k]=dict(n=sum(t['follows'] for t in vals),just=sum(t['open'] for t in vals),
                     word=sum(t['word'] for t in vals),disagree=sum(t['follows'] and not t['match'] for t in vals))
        for field in ('prob','gap','open','word'):
            cols=VIEWS if field in ('prob','gap') else VIEWS[:2]
            values={k:np.array([float(t[k][field]) for t in paired]) for k in cols}
            summary[field]={k:dict(mean=float(v.mean()),change=stats(v-values['original'],qs)) for k,v in values.items()}
            changes[arm,field]=values['delay']-values['original']
            if len(cols)>2:
                summary[field]['interaction']=stats(values['delay']-values['calendar']-values['gap']+values['original'],qs)
        result[arm]=summary
        print(arm,summary['same16'],summary['opening'],summary['prob']['delay'])
    result['difference']={k:stats(changes['uniform',k]-changes['sft420',k],qs) for k in ('prob','gap','open','word')}
    save(out/'results.json',result)
    save(out/'done.json',dict(api=0,stage=stage,source=sha(o/'done.json'),entry=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1],sys.argv[2])
