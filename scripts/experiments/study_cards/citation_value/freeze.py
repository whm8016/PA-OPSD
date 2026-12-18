from .pack import *
# Single reviewer, prior to the current score join. Recall-only prompts are reported separately.
DIRECT={1,13,18,22,26,58,59,60,61,66,75,76,81,85,94,100,108,121,132,133,139,145,147,152,180,182,204,210}
GENERAL={17,131,136,190,192}

def run(out):
    out.mkdir()
    src=BASE/'pack01'
    info=verify(src)
    assert info['code']==sha(Path(__file__).with_name('pack.py')) and info['plan']==sha(BASE/'预案.md')
    assert info['hashes']['anonymous.jsonl']=='483661a1e58cfa61f834449dd30a4e63062103dd1593fb5a77ad261024e5691c'
    items=read(src/'anonymous.jsonl')
    labels={}
    for i,z in enumerate(items,1):
        assert z['item']==i
        if i in DIRECT:tag='direct'
        elif i in GENERAL:tag='general'
        else:
            assert re.search('刚才|之前|上次',z['text'][:55])
            tag='implicit'
        labels[z['number'],z['digest']]=i,tag
    rows=read(src/'rows.jsonl')
    for x in rows:
        assert key(x['text'])==x['digest']
        i,tag=labels.pop((x['number'],x['digest']),(None,'number'))
        assert (tag=='number')==(x['tag']=='number')
        x.update(role=tag,item=i)
    assert not labels
    write(out/'frozen.jsonl',rows)
    cov={}
    for k in (False,True):
        g=[x for x in rows if k==x['possible']]
        c={}
        for a in ('number','direct','implicit','general'):
            t=[x for x in g if x['role']==a]
            c[a]=dict(n=len(t),people=len({x['id'] for x in t}),questions=len({x['q'] for x in t}))
        cov[str(k)]=c
    save(out/'done.json',dict(source=sha(src/'done.json'),code=sha(Path(__file__)),coverage=cov,api=0,hashes={'frozen.jsonl':sha(out/'frozen.jsonl')}))
    print(cov)
if __name__=='__main__':run(BASE/sys.argv[1])
