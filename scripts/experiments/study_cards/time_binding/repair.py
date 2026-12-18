"""Candidate repair from the public history. No reference information used at selection."""
from .relevance import *
from ..harness.cross import unpack,messages
from collections import defaultdict
def propose(cur,hist,records):
    now=fields(cur);strict=[]
    for i,text in enumerate(hist):
        f=fields(text)
        if f['date']<now['date'] and f['qid']!=now['qid']:
            strict.append((i,text,f))
    assert all(s in hist and fields(s)['date']<now['date'] for s in records)
    def sim(x):return len(set(x['concepts'][1:])&set(now['concepts'][1:]))
    def errors(group):return {x['qid'] for x in group if x['result']=='错误'}
    bad=errors([x for _,_,x in strict])
    good=[(sim(f),f['date'],-i,t) for i,t,f in strict if sim(f)>0 and f['result']=='正确']
    opts=[x for x in good if q(x[3]) not in bad]
    cbad=errors(list(map(fields,records)))
    positive=[i for i,t in enumerate(records) if t.endswith('结果: 正确') and q(t)!=now['qid'] and q(t) not in cbad]
    eligible=any(sim(fields(records[i])) for i in positive)
    stats=dict(eligible=eligible,raw_available=bool(good),unambiguous=bool(opts),changed=False)
    if eligible or not opts or not records:return list(records),stats
    rank,_,idx,winner=max(opts)
    assert winner not in records
    i=positive[0] if positive else len(records)-1
    after=list(records);after[i]=winner
    return after,dict(stats,changed=True,slot=i,source_index=-idx,shared=rank)
def build(out):
    out.mkdir()
    src=BASE.parent/'gold_evidence_first/inputs_v1/dev_prompts.jsonl'
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    dev=read(BASE/'full_panel01/dev.jsonl')
    items=[];trace=[]
    for x,p in zip(dev,read(src),strict=True):
        raw=dict(sample_id=p['sample_id'],messages=p['messages'][:2])
        assert x['id']==raw['sample_id']
        cur,hist=unpack(raw)
        assert len(hist)==199
        u,card,tail=split(x);before=card[H]
        assert cur==u
        after,z=propose(cur,hist,before)
        assert len(before)==len(after) and sum(a!=b for a,b in zip(before,after))==int(z['changed'])
        assert all(t in hist and date(t)<date(cur) for t in after)
        # Same-time and future events must not affect the result.
        assert (after,z)==propose(cur,[t if date(t)<date(cur) else cur for t in hist],before)
        content=messages(cur,{'prediction':x['prediction'],'card':dict(card,**{H:after})})
        y=dict(x,public=content,prompt=prompt(tok,content))
        assert split(y)[2]==tail and (x!=y)==z['changed'] and len(y['prompt'])+192<32768
        items.append(y);trace.append(dict(id=x['id'],q=x['q'],old=len(x['prompt']),new=len(y['prompt']),**z))
    assert len(items)==140
    write(out/'panel.jsonl',items);write(out/'trace.jsonl',trace)
    save(out/'done.json',dict(code=sha(Path(__file__)),plan=sha(BASE/'检索补位预案.md'),src=sha(src),api=0,
        hashes={f.name:sha(f) for f in out.iterdir()}))
    print(len(items),sum(t['changed'] for t in trace))
def score(out,folder):
    out.mkdir();p=BASE/folder
    assert verify(p)['code']==sha(Path(__file__)) and verify(BASE/'selection_base01')
    rows=[]
    for x,t,a in zip(read(p/'panel.jsonl'),read(p/'trace.jsonl'),read(BASE/'selection_base01/paired.jsonl'),strict=True):
        assert x['id']==t['id']==a['id']
        z,calc=examine(x,a)
        assert z['possible']==(t['changed'] or t['eligible'])
        assert len(z['labels'])<=len(a['ids'])+1
        rows.append(dict(**t,old_hit=a['available'],hit=z['available'],old_top=a['copy_match'],top=z['front']['match'],eligible_new=z['possible'],refs=a['refs']))
    write(out/'paired.jsonl',rows)
    summary={}
    for key,group in [('all',rows),('previously_missing',[x for x in rows if not x['eligible']]),('reference',[x for x in rows if x['refs']])]:
        info={k:sum(x[k] for x in group) for k in ['eligible','raw_available','unambiguous','changed','eligible_new','old_hit','hit','old_top','top','old','new']}
        summary[key]=dict(n=len(group),**info,availability=describe([x['eligible_new']-x['eligible'] for x in group],[x['q'] for x in group]),
            reference=describe([x['hit']-x['old_hit'] for x in group],[x['q'] for x in group]))
        print(key,len(group),info)
    save(out/'summary.json',summary)
    save(out/'done.json',dict(source=sha(p/'done.json'),code=sha(Path(__file__)),api=0,hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':
    if len(sys.argv)==2:build(BASE/sys.argv[1])
    else:score(BASE/sys.argv[1],sys.argv[2])
