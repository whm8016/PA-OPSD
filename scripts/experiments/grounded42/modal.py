"""A one-token change from describing a possible method to attributing it to a learner."""
import sys,re
from collections import Counter
from pathlib import Path
from . import R,SRC,TEACHER,read,rows,sha,dump,lines,inputs,qid,card,header
from ..tutor_harness20.design import encode,ids,tokenizer

PLAN=R/'可以和当时的比较约定.md'
SOURCE=SRC/'prior_steps.tsv'
META=Path('data/xes3g5m/official/XES3G5M/metadata/questions.json')
GROUPS=('clean','plain','process')
HERE=R/'canprep01'
OLD=R/'focus_fit02'
NAMES=('probe_smoke03','probe_fit03')


def two(old,step):
    assert re.fullmatch('[1-9][0-9]*',old) and step and not re.search(r'你|曾经|当时|可以|[。？！\[\]|]',step)
    before='你做过['+old+']，'
    suffix='先'+step+'。'
    initial=ids(before);pos=len(initial)
    assert ids('可以')==[73670] and ids('当时')==[101075]
    values={}
    for label,word in [('sample','当时'),('target','可以')]:
        full=before+word+suffix
        v=ids(full)
        assert initial+ids(word)+ids(suffix)==v and tokenizer().decode(v)==full
        values[label]=v
    diff=[i for i,(a,b) in enumerate(zip(values['target'],values['sample'],strict=True)) if a!=b]
    assert diff==[pos] and 0<pos<len(v)-1
    return values,pos,before,suffix


def build():
    a,_,_=inputs()
    guides=[v.split('\t') for v in SOURCE.read_text('utf8').splitlines()]
    steps=dict(guides);assert len(steps)==len(guides)==85
    meta=read(META)
    m=R/'targets/matches.jsonl';f=OLD/'payload/probe.jsonl'
    assert read(R/'targets/matches.json')['picks']==sha(m)
    q=R/'focused01/locked.json'
    assert read(q)['probe']==sha(f)==read(OLD/'payload/bind.json')['sha']['probe.jsonl']
    assert read(q)['active']==128 and read(OLD/'verified.json')['forward']==128
    evidence=R/'experience01/boundaries.jsonl'
    assert sha(evidence)==read(R/'experience01/locked.json')['boundaries']
    tasks=[];review=[]
    for i,(person,x,trial,w) in enumerate(zip(a,rows(m),rows(f),rows(evidence),strict=True),1):
        assert person['id']==x['id']==trial['id']==w['id'] and x['i']==i==trial['i']==w['i']
        assert qid(person)==x['q']==w['q']
        history=card(person)['可引用历史']
        assert len(history)==x['n_old']>0
        oldrow=x['selected']['prior'] if x['selected'] else history[0]
        old=oldrow.splitlines()[0][1:-1]
        assert old!=x['q'] and history.count(oldrow)==1
        assert sum(r.splitlines()[0]=='['+old+']' for r in history)==1
        assert oldrow.split('时间: ')[-1].splitlines()[0]<header(person).split('时间: ')[-1].splitlines()[0]
        assert oldrow.endswith(('结果: 正确','结果: 错误'))
        if x['selected']:
            assert x['selected']['old']==old and bool(x['selected']['success'])==oldrow.endswith('正确')
        record=meta[old]
        assert record['content'] and record['analysis']
        pair,index,pre,post=two(old,steps[old])
        prompts=trial['prompts']
        assert tuple(prompts)==GROUPS
        token={k:encode(t) for k,t in prompts.items()}
        assert all('['+old+']' in tokenizer().decode(u) for u in token.values())
        assert len(token['plain'])==len(token['process']) and token['plain']!=token['process']
        assert max(map(len,token.values()))+len(pair['target'])<=32768
        tasks.append(dict(i=i,id=x['id'],prompts=prompts,**pair,focus={k:index for k in pair}))
        image='-image_' in str(record['content'])+str(record['options'])
        review.append(dict(i=i,q=x['q'],old=old,verified=x['selected'] is not None,correct=oldrow.endswith('正确'),
            image=image,process=w['risk']=='过程',position=index+1,words=len(pair['target']),prior=oldrow,
            analysis=record['analysis'],proposed=pre+'可以'+post,attributed=pre+'当时'+post))
    assert set(row['old'] for row in review)==set(steps)
    counts={k:dict(Counter(str(x[k]) for x in review)) for k in ('verified','correct','image','process','position')}
    assert counts['verified']=={'True':99,'False':29} and counts['process']['True']==20
    assert len(set(x['id'] for x in tasks))==128 and len(set(x['q'] for x in review))==57
    return tasks,review,counts


def prepare(folder,write):
    assert folder.parent==R and folder.name.startswith('canprep')
    tasks,review,counts=build()
    if write:folder.mkdir()
    for k,v in [('probe',tasks),('review',review)]:
        name=folder/(k+'.jsonl')
        if write:lines(name,v)
        assert rows(name)==v
    lock=dict(n=128,parent=TEACHER,conditions=list(GROUPS),probe=sha(folder/'probe.jsonl'),
        review=sha(folder/'review.jsonl'),trainer=sha(SRC/'probe_gpu.py'),program=sha(Path(__file__)),plan=sha(PLAN),
        previous=sha(OLD/'verified.json'),prompts=sha(OLD/'payload/probe.jsonl'),changes=sha(SOURCE),metadata=sha(META),
        counts=counts,design='same prefix, one token can vs did, identical suffix',training=0,api=0,dev=0)
    name=folder/'locked.json'
    if write:dump(name,lock)
    assert read(name)==lock
    print(counts)
    return lock


if __name__=='__main__':
    mode,tag=sys.argv[1:]
    assert mode in ('stage','check') and re.fullmatch(r'canprep[0-9]{2}',tag)
    prepare(R/tag,mode=='stage')
