from .bank import *
def run(o):
    o.mkdir()
    f=B/'drop01/result'
    lessons=read(B/'drop01_in/lessons.json')[:2]
    people=rows(B/'drop01_in/train.jsonl')
    assert digest(f/'done.json')==read(o.parent/'evidence01/fork.json')['hashes']
    trace=rows(f/'steps.jsonl');acc=[]
    for k,step in enumerate(trace):
        arm=step['tag'];pred=rows(f/(arm+'.jsonl'))
        assert digest(f/(arm+'.jsonl'))==read(f/'done.json')['hashes'][arm+'.jsonl']
        d={t['i']:r for t,r in zip(people,pred,strict=True)}
        for j,x in enumerate(lessons[k%2]):
            r=d[x['i']]
            assert x['prompt']==r['prompt'] and step['people'][j]==x['i']
            assert [v for v in step['labels'][j] if v!=-100]==x['step']
            n=len(x['step']);z=len(commonprefix([x['prefix']+x['step'],r['tokens']]))-len(x['prefix'])
            used=step['active'][j]==1.
            row=dict(tag=arm,step=k%2+1,i=x['i'],active=used,pre=step['per'][j],post=step['after'][j],
                   grad=sum(g>0 for g in step['grad'][j]),length=n,common=z,reached=min(n,max(0,z+1)),generated=r['content'],hint=x['hint'])
            assert row['grad']==used*n
            add(o/'rows.jsonl',row)
            acc.append(row)
    summary={}
    for name,xs in [('enabled',[r for r in acc if r['active']]),('disabled',[r for r in acc if not r['active']]),('full',[r for r in acc if r['tag']=='full']),('second',[r for r in acc if r['active'] and r['step']==2])]:
        v=dict(rows=len(xs),ce_improved=sum(r['post']<r['pre'] for r in xs),gradient_tokens=sum(r['grad'] for r in xs),exact_prefixes=sum(r['reached'] for r in xs),hits=sum(r['common']>0 for r in xs),reference_prefix_matches=sum(r['common']>=0 for r in xs))
        summary[name]=v;print(name,v)
    assert len(acc)==72
    write(o/'counts.json',summary)
if __name__=='__main__':run(Path(sys.argv[1]))
