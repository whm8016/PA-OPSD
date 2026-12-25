"""Offline reconciliation of original inference, parsed rows, scores and the browsing copy."""
from collections import Counter
from .common import hashstr, read, rows, use, sha, lines, write

def run(out,view,tests,official,readout,claim,content):
    cert=read(use(view,'info.json'));check=read(use(tests,'verified.json'))
    assert check['stage']==view and check['offline'] and not check['errors']
    assert cert['claims']==claim and cert['content']==content and cert['sha']==sha(use(view,'新题对照.html'))
    meta=read(use(readout,'info.json'));rep=read(use(official,'report.json'));paid=read(use(content,'verified.json'))
    assert rep['upstream']==paid['upstream']=='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
    assert not rep['api'] and not rep['content_scored'] and rep['readout']==readout
    v={r['idx']:r for r in rows(use(view,'samples.jsonl'))}
    assert set(v)==set(range(140))
    data=rows(use(claim,'samples.jsonl'))
    key={(t['variant'],t['idx']):t for t in data}
    count=Counter(t['variant'] for t in data)
    assert len(count)==69 and set(count)==set(rep['models']) and set(count.values())=={140}
    raw=rows(use(readout,'samples.jsonl'));parsed=rows(use(official,'samples.jsonl'))
    assert len(raw)==len(parsed)==len(data)==len(key)==meta['n']
    texts={};math={};inputs={};used=set()
    for x in raw:
        name=x['model']+'@'+x['field'];i=x['idx'];r=key[name,i]
        assert (name,i) not in used
        used.add((name,i))
        assert all(x[k]==r[k] for k in x)
        s=r['contents'];g=v[i];display=g['arms'][name]
        assert (g['q'],g['u'],g['image'])==(r['q'],r['u'],r['image'])
        assert all(display[k]==r[k] for k in ('contents','tag','why','finished','quote','unsupported','prediction','empty','size'))
        assert texts.setdefault(s,r['quote'])==r['quote']
        if not r['image']:assert math.setdefault((r['q'],s),r['tag'])==r['tag']
        h=(i,r['model'],r['input_hash'])
        assert inputs.setdefault(h,s)==s
    checked=set();manifest=[]
    for x in parsed:
        k=(x['model'],x['i']);r=key[k]
        assert k not in checked and all(x[t]==r[t] for t in ('id','u','q','empty'))
        assert x['diag']==r['prediction'] and x['valid'] and x['content_sha']==hashstr(r['contents'])
        assert v[x['i']]['gold']==x['reference']
        checked.add(k)
        manifest.append(dict(variant=k[0],sample=k[1]+1,q=r['q'],prompt=r['input_hash'],reply=x['content_sha']))
    assert checked==used and len(inputs)==meta['distinct']
    subset=rows(use(content,'samples.jsonl'))
    for x in subset:
        r=key[x['model'],x['index']]
        assert r['field']=='J' and r['model'].endswith('_42') and all(x[t]==r[t] for t in ('id','q','input_hash','unsupported','finished'))
        assert x['body']==r['contents'] and x['math']==r['tag']
    assert len(subset)==168 and len({t['request'] for t in subset})==157 and sum(t['scores'] is None for t in subset)==3
    n=0
    for stage in meta['proof']:
        f=read(use(stage,'verified.json'));assert f['ok'] and f['steps']==f['api']==0 and f['mode']=='full'
        n+=f['n']
    result=dict(variants=len(count),persons=len(v),generations=n,references=len(used),unique_visible_model_inputs=len(inputs),
        unique_text=len(texts),unique_question_and_text=len(math),official=rep['upstream'],matches=len(subset),missing=3,
        original_requests=157,api=0,updates=0,viewer=cert['sha'],ok=True)
    lines(out/'samples.jsonl',manifest);write(out/'verified.json',result);print(result)
