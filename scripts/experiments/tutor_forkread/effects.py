from .factor import *
from statistics import mean
def verify(o,stage):
    o.mkdir();b=o.parent;d=b/stage;src=b/(stage+'_in');z=d/'result'
    assert read(d/'returned.json')==dict(sha=digest(d/'return.tar'),rc='0')
    cfg=read(z/'config.json');m=read(src/'manifest.json');v=read(z/'done.json')
    assert v['api']==v['steps']==0 and cfg['stage']==stage and cfg['input']==digest(src/'manifest.json')
    assert all(digest(src/f)==h for f,h in m['files'].items())
    assert digest(d/'worker.py')==m['code']['worker.py'] and m['extra']==digest(b/'单题拆分.md')
    orig=b/'fit02_in';old=read(orig/'manifest.json')
    assert m['replay_of']==digest(orig/'manifest.json') and m['sha']==old['sha']==v['models']
    assert m['plan']==cfg['plan']==digest(b/'预注册.md')
    assert digest(z/'effects.jsonl')==v['sha'] and v['penalty']==1.05
    assert digest(src/'math.json')==digest(orig/'math.json')
    tok=Tokenizer.from_file(str(TOK));ts=rows(src/'factor.jsonl')
    row=read(src/'math.json')['row'];prev={k:rows(orig/(k+'.jsonl'))[row] for k in ['plain','generic','hot_id']}
    for i,t in enumerate(ts):
        assert t['mask']==i and t['i']==108 and t['public'][1:]==prev['plain']['public'][1:]
        if i<32:
            w=encode(prev['plain'],''.join('\n'+p for j,p in enumerate(m['parts']) if i & 2**j),tok)
            assert dict(w,mask=i)==t
    names={0:'plain',31:'hot_id',32:'generic'}
    for i,n in names.items():assert ts[i]==dict(prev[n],mask=i)
    ys=rows(z/'effects.jsonl')
    by={(x['net'],x['mask']):x for x in ys}
    assert len(ys)==len(by)==99
    r={(x['net'],x['arm']):x for x in rows(b/'fit03/result/recheck.jsonl') if not x['i']}
    effect={};match=[]
    for x in ys:
        assert x['text']==tok.decode(x['suffix']) and x['suffix'][0]==x['proc']['best']
        if x['mask'] in names:
            prior=r[x['net'],names[x['mask']]]
            d=dict(net=x['net'],arm=names[x['mask']],same=prior['chosen']==x['suffix'][0],
                   delta=x['raw']['odds']-(prior['raw_info']['options']['x']['z']-prior['raw_info']['options']['1']['z']))
            match.append(d)
    for k in NETS:
        print(k,[(j,by[k,j]['text'][:5],round(by[k,j]['raw']['odds'],3)) for j in [0,32,1,2,4,8,16,15,31]])
        report={}
        for j in range(5):
            bit=1<<j
            pairs=[(by[k,h],by[k,h+bit]) for h in range(32) if not h&bit]
            changes=[b['raw']['odds']-a['raw']['odds'] for a,b in pairs]
            scores=[b['proc']['odds']-a['proc']['odds'] for a,b in pairs]
            starts=[sum(t['text'].startswith('x/10') for t in group) for group in zip(*pairs)]
            report[bit]=dict(mean=mean(changes),min=min(changes),max=max(changes),up=sum(v>0 for v in changes),down=sum(v<0 for v in changes),
                proc=mean(scores),x10=starts,delta=changes)
        effect[k]=report
        print(k,[(bit,round(u['mean'],3),u['x10']) for bit,u in report.items()])
    print('match',sum(x['same'] for x in match),max(abs(x['delta']) for x in match))
    write(o/'summary.json',dict(effects=effect,checks=match,parts=m['parts']))
    write(o/'passed.json',dict(passed=True,inputs=digest(src/'manifest.json'),verified=v['sha']))
if __name__=='__main__':verify(Path(sys.argv[1]),sys.argv[2])
