"""Locate first reference in actual generated tokens; never retokenize a response."""
from .compare import *
from ..time_binding.full_audit import summarize_reply
from ..citation_value.ground import grounding,unpack
from ..math_weight.chronology import data,src
def first_pos(text,ids,tok,cid):
    m=next((m for m in re.finditer(r'\[(\d+)\]',text) if m.group(1)!=cid),None)
    if m is None:return 0
    for j in range(1,len(ids)+1):
        if tok.decode(ids[:j]).startswith(text[:m.end()]):return j
    raise ValueError('No token path to first bracket')
def run(out,audit):
    out.mkdir()
    receipt=load(BASE/audit/'verified.json')
    o=BASE/receipt['stage']/'result'
    assert receipt['done']==sha(o/'done.json')
    assert all(sha(o/n)==h for n,h in verify(BASE/'snapshot01')['hashes'].items())
    data.verify(src)
    assert sha(BASE/audit/'paired.jsonl')==receipt['hashes']['paired.jsonl']
    panel=read(BASE/audit/'paired.jsonl')
    prompts=read(BASE/'panel01/dev.jsonl')
    raw=read(src/data.DEV_PROMPTS)
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    files=[FOLDERS[0]/'generate/responses.jsonl',TB/'full01/result/fixed_dev.jsonl',o/'plain_dev.jsonl',o/'paired_dev.jsonl']
    table=[]
    for t,x,h,*obs in zip(panel,prompts,raw,*map(read,files),strict=True):
        cur,hist=unpack(h)
        assert t['id']==x['id']==h['sample_id'] and cur==split(x)[0]
        z=dict(number=t['number'],q=t['q'],id=t['id'],empty=t['empty'])
        for a,y in zip(ORDER,obs,strict=True):
            assert y['content']==t[a]['text'] and x['prompt']==y['prompt']
            v=t[a]
            j=first_pos(v['text'],y['tokens'],tok,x['q'])
            assert (j==0)==v['silent'] and v['same16']
            assert v['early']==(v['hit'] and 0<j<=16)
            ground=grounding(x,hist,v['text'])
            z[a]=dict(first_token=j,first=v['first'],good=v['hit'],safe=v['safe'],delayed=v['hit'] and j>16,
              late_ref=j>16,early=v['early'],good_full=ground['all_good'],all_visible=ground['visible'],
              absent=bool(ground['absent']),outside=ground['any_out'],grounded=v['safe'] and not ground['any_out'],
              ref=v['ref'],underlying=ground['absent'])
        table.append(z)
    write(out/'positions.jsonl',table)
    result={}
    for name,sub in [('all',table),('empty',[t for t in table if t['empty']]),('present',[t for t in table if not t['empty']])]:
        d=result[name]=dict(n=len(sub))
        for a in ORDER:
            d[a]={k:sum(int(t[a][k]) for t in sub) for k in ['early','late_ref','delayed','good','safe','good_full','all_visible','absent','outside','grounded','ref']}
            positions=[t[a]['first_token'] for t in sub if t[a]['good']]
            d[a]['median']=float(np.median(positions)) if positions else None
        if name=='all':
            for a in ORDER[:3]:
                d['paired_vs_'+a]={k:describe([int(t['paired'][k])-int(t[a][k]) for t in sub],[t['q'] for t in sub]) for k in ['safe','good_full','grounded','ref','late_ref']}
    save(out/'results.json',result)
    save(out/'done.json',dict(source=sha(BASE/audit/'verified.json'),api=0,code=sha(Path(__file__)),hashes={p.name:sha(p) for p in out.iterdir()}))
    print({a:result['all'][a] for a in ORDER})
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
