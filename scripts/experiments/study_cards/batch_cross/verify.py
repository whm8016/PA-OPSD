"""Recount from raw replies and both label archives without importing results."""
from .panel import *
from collections import Counter,defaultdict

def run(out):
    out.mkdir()
    for name in ('compare01','results01','fit01/result','reach01','natural01','anchors02'):
        checked(BASE/name)
    old={x['id']:x for x in rows(PIV/'overall01/combined.jsonl')}
    p=BASE/'compare01'
    marks=read(BASE/'marks.json')
    assert digest(p/'blind.jsonl')==marks['source']
    keys={}
    for item,m in zip(rows(p/'blind.jsonl'),marks['scores'],strict=True):
        assert item['key']==m['key']
        keys[item['key']]=(item['text'],m['code'])
    raw={**RAW,**{a:BASE/'fit01/result'/f'{a}.jsonl' for a in ('u16','t16')}}
    t=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    counts=Counter()
    same=defaultdict(list)
    used=set()
    arms=['u4','t4','u16','t16']
    src=[BASE/'panel01/dev.jsonl',BASE/'results01/paired.jsonl',*raw.values()]
    for i,(x,y,*record) in enumerate(zip(*(rows(f) for f in src),strict=True),1):
        assert x['id']==y['id'] and x['q']==y['q'] and i==y['number']
        real=dict(zip(raw,record))
        assert real['u16']['tokens']==real['archived']['tokens']
        for a,z in real.items():
            verify(t,x,z)
            if a=='archived':continue
            v=y[a]
            assert v['text']==z['content'] and v['text'].strip()
            assert v['safe']==status(x,z['content'])['safe']
            counts[a+'_safe']+=v['safe']
        if not y['math']:continue
        known={old[x['id']][k]['text']:old[x['id']][k]['mark'] for k in ('uniform','vocab','binary')}
        for a in arms:
            v=y[a]
            if v['text'] in known:
                assert v['code']==known[v['text']] and 'key' not in v
                if a.endswith('16'):counts['old_reuse']+=1
            else:
                assert a.endswith('16') and keys[v['key']]==(v['text'],v['code'])
                used.add(v['key'])
                counts['new_slots']+=1
            assert v['valid']==(v['code']=='P')
            counts[a+'_pass']+=v['valid']
        c=''.join(y[k]['code'] for k in arms)
        z=''.join('1' if s=='P' else '0' for s in c)
        counts['math']+=1
        counts['retain_both']+=z=='1111'
        counts['gain']+=z=='0101'
        counts['loss']+=z=='1010'
        if set(c)<=set('PE'):
            counts['all_clear']+=1
            counts['gain_clear']+=c=='EPEP'
            counts['loss_clear']+=c=='PEPE'
            counts['net4_clear']+=int(z[1])-int(z[0])
            counts['net16_clear']+=int(z[3])-int(z[2])
            if c in ('EPEP','PEPE'): same[str(x['q'])].append([i,c])
        add(out/'details.jsonl',dict(number=i,q=x['q'],labels=c,pattern=z,notes=[y[a].get('note') for a in arms]))
    assert i==140 and used==set(keys) and len(used)==131
    a=read(BASE/'results01/stats.json')
    for k in arms:
        assert counts[k+'_pass']==a['text']['totals'][k] and counts[k+'_safe']==a['safe']['totals'][k]
    for k in ['gain','loss']:assert counts[k]==a['text']['totals']['same_'+k]
    assert counts['math']==86 and counts['old_reuse']+counts['new_slots']==172
    both={k:v for k,v in same.items() if len({c for i,c in v})==2}
    print(counts,both)
    write(out/'stats.json',dict(counts=counts,opposite=both,unique=len(used)))
    write(out/'done.json',dict(entry=digest(__file__),api=0,source={str(f):digest(f) for f in src},hashes={f.name:digest(f) for f in out.iterdir()}))

if __name__=='__main__':run(BASE/sys.argv[1])
