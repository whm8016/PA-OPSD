"""Mine observable violations on two orders and three seeds without touching the validation cohort."""
from collections import Counter,defaultdict
from .io import sha,read,write,rows,lines,use
from . import DIR,ROOT
from .coach import annotated,TOKEN,Tokenizer,render

CUES=('success','failure','same','other')
PATTERNS={
 'success':'旧题{tag}当时答对，不能记作同类答错。',
 'failure':'旧题{tag}当时答错，不能记作同类答对。',
 'same':'旧题{tag}的主关系相同，不能记作不同类。',
 'other':'旧题{tag}的主关系不同，不能记作可用的同类题。'}
FORBID={'success':{2},'failure':{1},'same':{0},'other':{1,2}}
def where(x,cue):
    match=[r==x['rel'][0] for r in x['rel'][1:]]
    return [bool(y) for y in {
        'success':x['correct'],'failure':[not v for v in x['correct']],
        'same':match,'other':[not v for v in match]}[cue]]

def evidence(x,cue,code):
    return [j for j,on in enumerate(where(x,cue)) if on and int(code[j+1]) in FORBID[cue]]

def select(sources,students):
    byid={x['i']:x for x in students if x['part']=='discover'}
    hit={k:[] for k in CUES};reps=set()
    for name in sources:
        validation=read(use(name,'verified.json'))
        assert validation['passed'] and validation['mode']=='fit'
        rep=validation['seed'];assert rep not in reps
        reps.add(rep)
        z=rows(use(name,'samples.jsonl'))
        assert len(z)==len(byid)==53
        for r in z:
            e=byid[r['i']]
            assert e['code']==r['code'] and e['u']==r['u']
            for order,act in enumerate(r['pred']['live']['outputs']):
                for cue in CUES:
                    assert not evidence(e,cue,e['code'])
                    for j in evidence(e,cue,act):
                        hit[cue].append(dict(i=e['i'],u=e['u'],c=e['cluster'],rep=rep,order=order,
                            j=j,code=act,truth=e['code'],part='discover',cue=cue))
    stats={}
    for key,data in hit.items():
        n,r,c=[len({x[k] for x in data}) for k in ('u','rep','c')]
        stats[key]=dict(people=n,seeds=r,clusters=c,times=len(data),cases=len({x['i'] for x in data}),
               examples=[e['i'] for e in data[:3]],passed=min(n,r,c)>=2)
    priority=sorted([k for k,a in stats.items() if a['passed']],key=lambda k:tuple(-stats[k][j] for j in ('people','clusters','times'))+(CUES.index(k),))
    assert reps=={42,314,2026}
    return hit,stats,priority

def hints(tok):
    # A neutral line must occupy exactly as many tokens as a real line in the final prompt.
    dummy=['旧题{tag}请先按要求仔细查看记录，再认真完成判断。','旧题{tag}请按给出的说明逐一查看。','旧题{tag}请先按要求查看记录，再完成判断。',
       '旧题{tag}请按说明查看，再完成判断。','旧题{tag}请按说明查看给定材料。','旧题{tag}请仔细阅读题干，按要求作答。',
       '旧题{tag}也请仔细检查给出的材料。','旧题{tag}请按上面说明仔细完成本次判断。','旧题{tag}请按照给出的要求，认真完成本次判断。']
    neutral={}
    def n(p,tag):return len(tok.encode(p.format(tag=tag)).ids)
    for cue,z in PATTERNS.items():
        match=[a for a in dummy if all(n(a,q)==n(z,q) for q in '甲乙')]
        assert match,(cue,n(z,'甲'),[n(a,'甲') for a in dummy])
        neutral[cue]=match[0]
    return neutral

def hint(x,rev,cue,patterns):
    which=where(x,cue)
    if not any(which):return ''
    txt=''.join(patterns[cue].format(tag=k) for k,on in zip('甲乙',which[::-1] if rev else which) if on)
    return '\n错稿复核提示：'+txt

def run(out,source,*sources):
    data=annotated(source)
    hits,stats,priority=select(sources,data)
    lines(out/'failures.jsonl',[e for v in hits.values() for e in v])
    print(stats,priority,flush=True)
    neutral=hints(Tokenizer.from_file(str(TOKEN)))
    write(out/'lessons.json',dict(inputs=sources,source=source,stats=stats,priority=priority,patterns=PATTERNS,
        control=neutral,sha=sha(DIR/'experience.py'),plan=sha(ROOT/'经验筛选约定.md')))
    lines(out/'samples.jsonl',[dict(i=x['i'],q=x['q'],u=x['u']) for x in data if x['part']=='discover'])

def compile_tasks(tok,x,rev,priority,neutral):
    tasks=[render(tok,x,rev,'public'),dict(render(tok,x,rev,'teacher'),arm='plain')]
    for k in priority:
        for role,t in [('note',PATTERNS),('blank',neutral)]:
            tasks.append(dict(render(tok,x,rev,'teacher',hint(x,rev,k,t)),arm=k+'_'+role))
        assert len(tasks[-1]['ids'])==len(tasks[-2]['ids'])
    return tasks
