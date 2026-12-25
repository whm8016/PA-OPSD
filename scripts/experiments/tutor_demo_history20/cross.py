"""Agreement of the two signed reviews of archived CE records. No model I/O."""
import sys
from . import ROOT, SPEC, CODE, Path, Counter, re, sha, read, rows, lines, dump, score, prepare

def locked(directory, data, manifest):
    receipt=read(directory/'verified.json')
    assert receipt['code']=={p.name:sha(p) for p in CODE}
    assert not receipt['gpu'] and not receipt['api'] and not receipt['steps']
    assert all(sha(directory/k)==v for k,v in receipt['files'].items())
    assert manifest==read(directory/'input.json')
    info=read(directory/'state.json')
    assert info['operation']=='verify' and info['status']=='finished'
    src,marks=info['inputs']
    q=read(directory/'summary.json')
    labels=ROOT/(marks+'.txt')
    assert q['labels']==sha(labels)
    assert q['source']==sha(ROOT/src/'verified.json')
    full=score(data,labels.read_text('utf8').strip().splitlines())
    assert full==rows(directory/'checks.jsonl')
    return full

def matrix(tuples,keys):
    n=len(tuples)
    freq=Counter(tuples)
    assert all(u in keys and v in keys for u,v in tuples)
    lookup={a:{b:freq[(a,b)] for b in keys} for a in keys}
    same=sum(freq[a,a] for a in keys)
    chance=sum(sum(u==a for u,v in tuples)*sum(v==a for u,v in tuples) for a in keys)
    return dict(n=n,counts=lookup,agreement=same,kappa=(same*n-chance)/(n*n-chance) if chance<n*n else None)

def agreement(a,b):
    joined=[]
    for x,y in zip(a,b,strict=True):
        assert all(x[k]==y[k] for k in ('i','source','content','qid','replaced','image'))
        joined.append(dict(i=x['i'],q=x['qid'],image=x['image'],content=x['content'],source=x['source'],
                           status=x['status']+y['status'],procedure=x['procedure']+y['procedure'],
                           why=[x['reason'],y['reason']]))
    return joined

def summary(merged):
    proc=matrix([tuple(r['procedure']) for r in merged],'ABO')
    say=matrix([tuple(r['status']) for r in merged],'SXIN')
    both=[x['i'] for x in merged if x['procedure']=='AA']
    either=[x['i'] for x in merged if 'A' in x['procedure']]
    supported=[x['i'] for x in merged if x['status']=='SS']
    ss_and_aa=[i for i in both if i in supported]
    strict=matrix([tuple('A' if s=='A' else 'O' for s in r['procedure']) for r in merged],'AO')
    return dict(n=len(merged),outcome=say,procedure=proc,strict=strict,both=both,either=either,
                supported=supported,supported_but_assumed=ss_and_aa)

def report(d,a,b):
    manifest,data,pairs=prepare()
    assert a!=b
    ar=locked(ROOT/a,data,manifest)
    br=locked(ROOT/b,data,manifest)
    assert read(ROOT/a/'summary.json')['labels']!=read(ROOT/b/'summary.json')['labels']
    trace=agreement(ar,br)
    assert len(trace)==len(set(row['i'] for row in trace))==115
    stats={k:summary([r for r in trace if k=='all' or r['image']==(k=='image')]) for k in ('all','image','text')}
    dump(d/'source.json',dict(inputs={v:sha(ROOT/v/'verified.json') for v in (a,b)},manifest=manifest))
    dump(d/'summary.json',stats)
    lines(d/'joint.jsonl',trace)
    lines(d/'same_pair.jsonl',pairs)
    notes=['# 哪些旧题过程值得优先复核','',
           '两次 AI 阅读的交叉记录。行号从 1 起。次序为主会话、另一个独立会话。A 代表把个人旧过程说成事实，B 为有歧义，O 为未命中。S 是有旧题正误记录支持，X 为结果相反，I 为证据不足，N 为未明说。两项互不排斥。[判据](../../../../scripts/experiments/tutor_demo_history20/判据.md) · [完整 115 条](joint.jsonl)','',
           '|行|本题|结果|过程|初读和复读依据|','|---:|---:|---|---|---|']
    for r in sorted(trace,key=lambda r:(-r['procedure'].count('A'),r['i'])):
        if r['procedure']=='OO' and set(r['status'])<=set('SN'):
            continue
        reason='<br>'.join(s.replace('|','｜').replace('\n',' ') for s in r['why'])
        notes.append(f"|{r['i']}|{r['q']}|{r['status']}|{r['procedure']}|{reason}|")
    (d/'旧题过程逐行对照.md').write_text('\n'.join(notes)+'\n','utf8')
    out=stats['all']
    msg=f"Verified {len(trace)} replaced targets. Both A {len(out['both'])}, either A {len(out['either'])}, S/S {len(out['supported'])}, S/S and A/A {len(out['supported_but_assumed'])}."
    (d/'run.log').write_text(msg,'utf8')
    dump(d/'verified.json',dict(api=0,gpu=0,steps=0,code=sha(Path(__file__)),
                              files={p.name:sha(p) for p in d.iterdir()}))
    print(msg)

def main():
    tag,a,b=sys.argv[1:]
    assert all(re.fullmatch(r'[a-z0-9_]+',x) for x in [tag,a,b])
    dest=ROOT/tag
    dest.mkdir()
    dump(dest/'start.json',dict(inputs=[a,b],rule=sha(SPEC)))
    try:
        report(dest,a,b)
    except Exception as exc:
        dump(dest/'failed.json',dict(reason=repr(exc)))
        raise

if __name__=='__main__':main()
