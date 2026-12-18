"""Verify the same-example training intervention and exact decoded operator fork."""
from .bank import *
from collections import Counter
import hashlib,re
def run(o):
    o.mkdir()
    tok=Tokenizer.from_file(str(TOK));g=o.parent/'bank02'
    for name,h in read(g/'report.json')['inputs'].items():assert digest(P/name)==h
    # Strict count: the first differing vocabulary items themselves are different binary operators.
    ops={'×','÷','+','-','−','*','/'}
    match=[]
    for x in rows(g/'forks.jsonl'):
        v,w=[tok.decode([x[k]]).strip() for k in ('l','r')]
        if v in ops and w in ops and v!=w:match.append(x)
    assert len(match)==1 and match[0]['i']==263
    x=match[0];source=B/'drop01_in';f=B/'drop01/result'
    assert read(B/'audit_drop01/passed.json')['passed']
    for root,h in [(source,read(source/'manifest.json')['files']),(f,read(f/'done.json')['hashes'])]:
        for k,v in h.items():assert digest(root/k)==v
    assert read(f/'config.json')['input']==digest(source/'manifest.json')
    people=rows(source/'train.jsonl');d={r['i']:r for r in people}
    t=d[263];q=facts(t)[0];assert q=='2189'
    lesson=read(source/'lessons.json');task=lesson[1][3]
    assert task['i']==263 and task['prompt']==t['prompt'] and task['donor']==7
    assert tok.decode(task['step'])==task['hint']
    yy=rows(f/'steps.jsonl')
    terms={'24 = x × 2 + 6':9,'24 = 2x + 6':9,'24 = x + 6 + 2x':6}
    valid=Counter();by={}
    for a in read(source/'manifest.json')['arms']:
        tag='full' if a is None else 'omit'+str(a)
        y=[r for r in yy if r['tag']==tag]
        assert len(y)==2
        for j,r in enumerate(y):
            assert r['people']==[v['i'] for v in lesson[j]]
            assert r['active']==[float(v['i']!=a) for v in lesson[j]]
            assert r['lr']==1e-5 and r['error']<2e-6 and r['norm']>0
            for v,lab,grad in zip(lesson[j],r['labels'],r['grad'],strict=True):
                assert [u for u in lab if u!=-100]==v['step']
                assert all((m>0)==(l!=-100 and v['i']!=a) for m,l in zip(grad,lab,strict=True))
        receipt=read(f/(tag+'_receipt.json'))
        assert receipt['count']==2 and receipt['frozen'] and receipt['delta']>0
        with (B/'weights02'/tag/'adapter_model.safetensors').open('rb') as z:
            assert hashlib.file_digest(z,'sha256').hexdigest()==receipt['sha']
        rs=rows(f/(tag+'.jsonl'))
        assert len(rs)==len(people) and all(g['id']==h['id'] and g['prompt']==h['prompt'] and g['prediction']==h['prediction'] for g,h in zip(people,rs))
        v=next(u for u in rs if u['id']==t['id'])
        eq,=[k for k in terms if k in v['content']]
        assert tok.decode(v['tokens'])==v['content']
        valid[terms[eq]]+=1
        r=y[1]
        raw=task['prefix']+task['step']
        item=dict(tag=tag,sha=receipt['sha'],eq=eq,implied=terms[eq],math=terms[eq]*2+6==24,
          before=r['per'][3],after=r['after'][3],active=r['active'][3],grad_tokens=sum(e>0 for e in r['grad'][3]),
          shared=len(commonprefix([raw,v['tokens']]))-len(task['prefix']),text=v['content'],tokens=v['tokens'])
        by[tag]=item
        add(o/'interventions.jsonl',item)
        print(tag,round(item['before'],4),round(item['after'],4),item['shared'],item['grad_tokens'],item['math'])
    good=by['full'];bad=by['omit149'];cur=commonprefix([good['tokens'],bad['tokens']])
    assert cur==x['prefix'] and good['tokens'][len(cur)]==x['l'] and bad['tokens'][len(cur)]==x['r']
    assert x['l'] not in task['step'] and x['r'] not in task['step']
    assert valid=={9:8,6:1}
    assert good['shared']==bad['shared']==0
    short=[]
    for arm in ('full','omit149'):
        path=B/'short01/result'
        assert digest(path/(arm+'.jsonl'))==read(path/'done.json')['hashes'][arm+'.jsonl']
        r=next(v for v in rows(path/(arm+'.jsonl')) if v['id']==t['id'])
        assert r['prompt']==t['prompt'] and r['prediction']==t['prediction']
        short.append(dict(arm=arm,text=r['content']))
    write(o/'fork.json',dict(fork=x,task=task,short=short,source=digest(source/'manifest.json'),
        hashes=digest(f/'done.json'),data=digest(g/'forks.jsonl'),entry=digest(__file__),operator_pairs=len(match)))
if __name__=='__main__':run(Path(sys.argv[1]))
