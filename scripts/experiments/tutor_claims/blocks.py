"""Local and GPU-compatible cell construction (no references, no score input)."""
from random import Random

def phrasing(old, family):
    if family=='fit':
        return f'小同学，你之前在[{old}]里',('做对了','没做对')
    if family=='held':
        return f'回想一下，你上次做[{old}]这道题时，',('答对了','答错了')
    raise ValueError(family)

def encoded(tok,prefix,suffix):
    def raw(s):return tok.encode(s,add_special_tokens=False)
    pre=raw(prefix)
    joint=raw(prefix+suffix)
    # Prefix conditioning is identical across both alternatives.
    if joint[:len(pre)]==pre:target=joint[len(pre):]
    else:target=raw(suffix)
    assert target and tok.decode(pre)==prefix and tok.decode(pre+target)==prefix+suffix
    return pre,target,joint==pre+target

def group_examples(block,field,reverse,task,tok,ids):
    group=[]
    for case in block['cases']:
        cur,h,_=task.split(case)
        if reverse:case=task.change(case,h[task.H][::-1])
        now,good,bad=task.facts(case)
        assert len(good)==len(bad)==1
        prompt=ids(tok,case['public'])
        for key in sorted(good|bad):
            prefix,words=phrasing(key,field)
            for j,word in enumerate(words):
                p,s,merged=encoded(tok,prefix,word)
                group.append(dict(block=block['key'],id=case['id'],cur=now,old=key,
                      sign=1 if key in good else -1,choice=j,prompt=prompt,prefix=p,target=s,canonical=merged))
    assert len(group)==8
    assert group[0]['prompt']!=group[4]['prompt']
    assert [g['old'] for g in group[:4]]==[g['old'] for g in group[4:]]
    assert [g['sign'] for g in group[:4]]==[-g['sign'] for g in group[4:]]
    return group

def pick(records,seed,limit,randomize=False):
    pool=list(records)
    Random(seed).shuffle(pool)
    if not randomize:pool.sort(key=lambda r:(r['hits'],r['m']))
    result=[]
    for r in pool:
        if any(t['cur']==r['cur'] for t in result):continue
        result.append(r)
        if len(result)==limit:return result
    raise ValueError('insufficient distinct current questions')
