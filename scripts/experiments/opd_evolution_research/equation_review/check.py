"""CPU-only exact draft, label shift, source, denominator and emitted-token checks."""
from .common import *
from .ship import verify
from .equation import assess,clean,root
from .prepare import render
from tokenizers import Tokenizer
import math
EOS=151645
def measure(t,tok,x):
    ids=t['tokens']
    assert 0<len(ids)<=36 and EOS not in ids[:-1]
    assert tok.decode(ids,skip_special_tokens=True)==t['text']
    return dict(**assess(t['text'],x),extra=len(t['text'].strip().splitlines())>1,cap=ids[-1]!=EOS)

def run(out,folder,proof=''):
    p,r,s,d=verify(folder)
    cfg=read(use(s['panel'],'verified.json'))
    assert cfg['plan']==s['plan']==sha(ROOT/'研究约定.md')
    tok=Tokenizer.from_file(str(TOK))
    assert cfg['tokenizer']==sha(TOK)
    records=rows(p/'tasks.jsonl')
    assert records==rows(use(s['panel'],'fit_one.jsonl'))[:s['n']]
    origin={t['i']:t for t in rows(use(cfg['panel'],'fit_one.jsonl'))}
    table={r['q']:r for r in rows(use(cfg['roles'],'samples.jsonl'))}
    a={r['q']:r for r in rows(prior('algebra02','samples.jsonl'))}
    gold={}
    for t in records:
        v=table[t['q']]
        assert t==render(tok,origin[t['i']],v,a[t['q']])
        assert tok.decode(t['gold'],skip_special_tokens=True)==v['reference']
        assert v['base']==root(v['reference'])
        gold[t['i']]=v
    data=rows(r/'samples.jsonl')
    assert len(data)==d['samples']==2*len(records)==2*s['n']
    assert d['unchanged'] and d['updates']==0 and d['api']==0
    batch=s['batch'];stats=[];keys=set()
    for i in range(0,len(records),batch):
        g=records[i:i+batch]
        for ran in (0,1):
            start=2*i+len(g)*ran
            for t,y in zip(g,data[start:start+len(g)],strict=True):
                k=(t['i'],ran)
                assert k not in keys and y['i']==k[0] and y['random']==k[1] and y['batch']==len(g)
                keys.add(k)
                assert y['seed']==s['seed']+i+ran and y['q']==t['q']
                v=gold[y['i']]
                x=v['base']
                before=measure({'tokens':y['draft'],'text':y['raw']},tok,x)
                raw=y['draft']
                assert list(y['views'])==s['views'] and len({len(t['head'][k]) for k in 'NWM'})==1
                checks={}
                for view,z in y['views'].items():
                    assert z['head'][:len(t['head'][view])]==t['head'][view]
                    assert z['head'][len(t['head'][view]):]==raw+([EOS] if raw[-1]!=EOS else [])+t['suffix']
                    assert z['n']==len(t['gold'])==len(z['logps'])==len(z['top'])
                    assert all(math.isfinite(a) and a<=1e-5 for a in z['logps'])
                    checks[view]=dict(**measure(z,tok,x),logp=sum(z['logps']),unit_logp=sum(z['logps'])/z['n'],
                       greedy_teacher_forced=bool(z['top']==t['gold']),canonical=bool(z['tokens']==t['gold']))
                stats.append(dict(i=t['i'],u=t['u'],q=t['q'],cluster=t['cluster'],group=v['group'],stochastic=ran,
                                  reference=v['reference'],truth=x,role=v['role'],body=v['body'],draft=before,results=checks))
    lines(out/'samples.jsonl',stats)
    assert len(d['checks'])==2
    for x in d['checks']:
        t=records[0]
        assert x['i']==t['i']
        z=data[0]['views'][x['view']]
        for row in x['audit']:
            assert row['seq']==len(z['head'])-1+row['j'] and row['token']==t['gold'][row['j']]
    mx=max(v['error'] for x in d['checks'] for v in x['audit'])
    print('Independent no-padding vs stepwise max error',mx)
    assert mx<0.1
    if s['mode']=='probe':
        ok=read(use(proof,'verified.json'))
        assert ok['pass'] and ok['src']==s['src'] and ok['panel']==s['panel']
        assert stats[:8]==rows(use(proof,'samples.jsonl'))
        assert data[:8]==rows(ROOT/ok['folder']/'result/samples.jsonl')
    counts={k:sum(t['results'][k]['correct'] for t in stats) for k in s['views']}
    info=dict(folder=folder,n=s['n'],mode=s['mode'],src=s['src'],panel=s['panel'],api=0,updates=0,
              peak=d['peak'],max_error=mx,counts=counts,controls=len(keys),drafts=sum(t['draft']['correct'] for t in stats))
    info['pass']=True
    write(out/'verified.json',info)
    print(info)
