"""Build a shadow copy of public inputs, with one strictly prior success when absent."""
import sys,json
from collections import defaultdict,Counter
from .panel import root,tr,raw,epi,read,dump,line,sha,fields,it,rel,prompt,src,fp,tp
from ..classifier_content import unpack

def choose(current,hist,lookup):
    f=fields(current)
    q=f['qid']
    candidates=defaultdict(list)
    for j,t in enumerate(hist):
        v=fields(t)
        a=v['qid']
        if a!=q and (a,q) in lookup and v['date']<f['date']:
            candidates[a].append((v['date'],j,v['result']))
    ranked=[(lookup[a,q]=='同构',max(v)[0],-int(a),a,max(v)[1]) for a,v in candidates.items() if all(z[2]=='正确' for z in v)]
    return max(ranked)[-2:] if ranked else (None,None)

def add(msg,history):
    header,rest=msg[1]['content'].split('\n学情记录\n')
    s,tail=rest.split('\n预测诊断：')
    card=json.loads(s)
    if not history or history in card['可引用历史']:return msg
    card['可引用历史'].append(history)
    return [msg[0],dict(msg[1],content=header+'\n学情记录\n'+json.dumps(card,ensure_ascii=False)+'\n预测诊断：'+tail)]
def build(out):
    lookup={k:v['kind'] for k,v in rel.items() if v['kind'] in ('同构','变式')}
    assert len(lookup)==209
    counts=Counter()
    for r,x in zip(raw,tr,strict=True):
        cur,h=unpack(r);f=fields(cur)
        assert r['sample_id']==x['sample_id'] and x['current']==f['qid'] and len(h)==199
        a,pos=choose(cur,h,lookup)
        assert a==x['selected']
        original=epi[r['sample_id']]['public']
        hist=json.loads(original[1]['content'].split('学情记录\n')[1].split('\n预测诊断：')[0])['可引用历史']
        assert all(t in h and fields(t)['date']<f['date'] for t in hist)
        image=bool(a and (it[a]['images'] or it[f['qid']]['images']))
        visible=bool(a and any(fields(t)['qid']==a and fields(t)['result']=='正确' for t in hist))
        update=bool(a and not image and not visible)
        msg=add(original,h[pos] if update else None)
        assert (msg!=original)==update
        assert add(msg,h[pos] if update else None)==msg
        counts['none' if not a else ('image' if image else 'text')+('_present' if visible else '_absent')]+=1
        line(out/'public.jsonl',dict(id=r['sample_id'],public=msg))
        line(out/'check.jsonl',dict(row=x['row'],qid=x['current'],old=a,event=pos+1 if a else None,visible=visible,image=image,insert=update,added_tokens=len(prompt(msg))-len(prompt(original))))
    summary=dict(counts=counts,sha=sha(out/'public.jsonl'),checks=sha(out/'check.jsonl'),inputs={str(p):sha(p) for p in [src,fp,tp/'train420.jsonl',tp/'pairs.jsonl']},updates=0,api=0)
    assert counts['text_absent']==60 and counts['text_present']==40
    dump(out/'verified.json',summary)
    print(summary)
if __name__=='__main__':
    dest=root/sys.argv[1];dest.mkdir()
    build(dest)
