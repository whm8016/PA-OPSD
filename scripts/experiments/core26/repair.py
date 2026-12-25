"""Bind the reviewed v2 prompts to the immutable v1 materials. No new responses."""
from . import *
from .plan import AUD,DATA,verify,definition
from .build import vars_for
from .corpus import cleaned
from datetime import datetime
from collections import Counter
from copy import deepcopy
import sys,shutil,json,re
FIRST=R.with_name('core26_20261221_r1')
SRC=FIRST/'referents01'
REF=SRC/'verified.json'
NEW='core26_20261221_r2'
notes={
 39:('你没答对那道两人分7根冰糕的题。','刚才那道题我们没做对，现在再练一次。','两人分七根冰糕确为错题，期间另有作答。'),
 78:('你答对过把12盒牛奶装进两个相同袋子的题。这次要把9颗糖分给阿呆和阿瓜，','这道题虽然也是把9分成两份，但','旧题总数12、两袋相同，新题总数9、两人可区分。将旧稿含混的赞扬并入被替换部分。'),
 80:('你没答对那道求等边三角形内角的题，','上次那道题没做对，','卡中还有另一道三角形错题。明确说等边三角形。')
}
def revise(i,obj):
    f=deepcopy(obj)
    if i not in notes:return f
    after,before,why=notes[i]
    assert f['first'].startswith(before)
    f['first']=after+f['first'][len(before):]
    if i==78:
        head='小同学，'
        assert f['pre'].startswith(head) and f['prefix'][:len(encode(head))]==encode(head)
        f['negative']=f['pre'][len(head):]+f['negative']
        f['pre']=head
        f['prefix']=encode(head)
    assert f['pre']+f['negative']==obj['pre']+obj['negative']
    assert cleaned(f['first'])==f['first']
    f['revision_note']=why
    return f
def seal():
    assert R.name==NEW
    assert sha(REF)=='35041695af38385f0ce03d916dfca1691575faec55441eb80b63719d7ece0027'
    assert sha(FIRST/'plan.json')=='68e84925ac1340867bb8440c6c3c768560c0415d04766d49699d4304d4b6ec65'
    earlier=read(FIRST/'plan.json')['definition']
    a,d=FIRST/'audit02',FIRST/'data02'
    va,vd=read(a/'verified.json'),read(d/'verified.json')
    for home,m in [(a,va),(d,vd),(SRC,read(REF))]:
        assert all(sha(home/k)==v for k,v in m['files'].items())
    assert earlier['audit']==sha(a/'verified.json') and earlier['data']==sha(d/'verified.json')
    assert va['source_code']==sha(S/'audit.py') and vd['script']==sha(S/'build.py')
    assert read(REF)['source']==sha(S/'referents.py')
    assert not any(k.exists() for k in (AUD,DATA,R/'plan.json'))
    fit=[];p0=[];log=[];audit=[];changes=[];public=[]
    for i,(ev,x,o,f,b,l) in enumerate(zip(rows(SRC/'events.jsonl'),rows(SRC/'candidates.jsonl'),rows(a/'audit.jsonl'),
             rows(d/'fit.jsonl'),rows(d/'p0.jsonl'),rows(d/'ledger.jsonl'),strict=True),1):
        assert ev['row']==x['row']==i and ev['id']==x['id']==o['id']==f['id']==b['id']==l['id']==earlier['fit'][i-1]
        assert x['original_demo']==l['text']==ev['training'] and ev['after']==x['candidate_demo']
        assert x['public']==f['public']==b['public'] and x['teacher']==f['teacher']==b['teacher']
        assert '另一组对边' not in x['teacher'][1]['content']
        assert f['full']==encode(l['text'])+[EOS]
        demo=cleaned(ev['after']);old=o['correction']
        fx=revise(i,old);edits=[]
        if old!=fx:
            edits.append(dict(field='first',old=old['first'],new=fx['first'],reason=fx['revision_note'],
                              old_prefix=old['pre'],new_prefix=fx['pre']))
            o['first_review']+=' 复测修订。'+fx['revision_note']
        o['correction']=fx
        assert (not fx)==(f['kind']=='X')
        if ev['edited']:
            edits.append(dict(field='full',old=l['text'],new=demo,reason=ev['evidence'],
                              records=ev['identified'],other_options=ev['events']))
        if edits:changes.append(dict(row=i,id=f['id'],changes=edits))
        if ev['edited']:l['changed']=True
        f['full']=encode(demo)+[EOS]
        assert len(f['full'])<=320 and engine().decode(f['full'][:-1])==demo
        l.update(text=demo,full_tokens=len(f['full']),reviewed_again=ev['edited'])
        opts=vars_for(fx)
        if fx:
            p=fx['prefix'];good=encode(fx['first']);bad=encode(fx['negative'])
            assert p==old['prefix'][:len(p)] and engine().decode(p+good)==fx['pre']+fx['first']
            assert good!=bad and EOS not in good+bad and len(good)>0 and len(bad)>0
            assert fx['quote'] in fx['negative']
            f['corr']=dict(gold=p+good,keep=[0]*len(p)+[1]*len(good))
            b.update(pre=p,good=good,bad=bad)
            l.update(first=fx['first'],first_tokens=len(good))
        else:
            b.update(good=f['full'])
        assert b['variants']['E']==f['extra']==opts['E']==l['variant']
        b.update(variants=opts)
        audit.append(o);fit.append(f);log.append(l);p0.append(b)
        public.append(dict(row=i,i=i-1,id=x['id'],q=x['q'],source=x['source'],original_demo=o['raw_demo'],
            archived_demo=x['original_demo'],demo=demo,public=x['public'],teacher=x['teacher'],first=fx,
            teacher_feedback=f['extra'],evidence=ev['identified'],decision=o['first_review'],edits=edits))
    assert len(fit)==128 and [x['id'] for x in fit]==earlier['fit']
    assert sum(x['corr'] is not None for x in fit)==29
    assert log[72]['text'].count('这条底与它的对边')==1 and all('另一组对边' not in x['text'] for x in log)
    assert all('这道题虽然也是把9' not in x['first'] for x in log)
    AUD.mkdir();DATA.mkdir()
    for name in ('dev_overlap.jsonl','demo.tsv','correct.tsv'):shutil.copyfile(a/name,AUD/name)
    lines(AUD/'audit.jsonl',audit);lines(AUD/'changes.jsonl',changes)
    lines(AUD/'materials.jsonl',public)
    va.update(review=sha(REF),original=sha(a/'verified.json'),scope='clarifications and corrections after training, v2 frozen',
              files={q.name:sha(q) for q in AUD.iterdir()})
    dump(AUD/'verified.json',va)
    for name,series in [('fit',fit),('p0',p0),('ledger',log)]:lines(DATA/(name+'.jsonl'),series)
    shutil.copyfile(d/'dev.jsonl',DATA/'dev.jsonl')
    assert sha(DATA/'dev.jsonl')==vd['files']['dev.jsonl']
    def touched(k):
        return [x['row'] for x in changes if any(r['field']==k for r in x['changes'])]
    stats=dict(n=128,dev=140,audit=sha(AUD/'verified.json'),script=sha(__file__),review=sha(REF),
               revision_description=sha(R/'复测约定.md'),full_changed=touched('full'),first_changed=touched('first'),
               sources=vd['sources'],counts=dict(Counter(x['kind'] for x in fit)),demo=sum(x['full_tokens'] for x in log),
               first=sum(x['first_tokens'] for x in log),fallback=sum(x['full_tokens'] for x in log if not x['first_tokens']),
               masked=sum(len(x['pre']) for x in p0),files={q.name:sha(q) for q in DATA.iterdir()},api=0)
    dump(DATA/'verified.json',stats)
    for f in ['判读约定.md','原题补核约定.md','补充分析约定.md','历史机会核对.md','旧稿与当稿核对约定.md']:
        shutil.copyfile(FIRST/f,R/f)
    for f in ['math01','figures01','figure_math01','links02']:
        shutil.copytree(FIRST/f,R/f)
    plan=definition()
    for k in ('fit','dev','optimizer','parents','probe','loss','arms','sealed','rollout','dev_budget','paired','proposal'):
        assert plan[k]==earlier[k]
    dump(R/'plan.json',dict(frozen=datetime.now().astimezone().isoformat(),definition=plan))
    assert plan==verify()
    print('plan',sha(R/'plan.json'),stats)

if __name__=='__main__':
    assert R.name==NEW
    if sys.argv[1:] == ['freeze']:seal()
    elif sys.argv[1:] == ['reuse']:
        from .baselines import reuse
        reuse()
    else:raise SystemExit(1)
