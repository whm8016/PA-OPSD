"""Known-concept fallback for otherwise empty cards. Separate protocol, no automatic release."""
from . import *
from ..clean420.verify import TOK, DATA
from ..study_cards.plan_a import train
from ..study_cards.classifier_content import kind
from ..history_retrieval420.embed import stem,fields
from ..history_alignment420 import STEM
from transformers import AutoTokenizer
import sys,copy

def cue(s):
    t=stem(s)
    if STEM.search(t):return '内角和'
    if '求出下面符号代表的值' in t and t.count('\\blacksquare')>=2 and '=' in t:
        return '方块方程'
    return None

def add_card(now,history,public):
    """No reference text, row number, diagnosis or score is used to rank a past question."""
    user=public[1]['content']
    before,rest=user.split('学情记录\n')
    card,after=rest.split('\n',1)
    brief=json.loads(card)
    assert before.removeprefix('当前题\n').strip()==now.strip()
    target=cue(now)
    if brief['可引用历史'] or brief['相关作答数'] or not target:return public,None
    cur=fields(now)
    old=[]
    for pos,t in enumerate(history,1):
        p=fields(t)
        gap=(cur['date']-p['date']).total_seconds()
        if gap>0 and p['result'] in ('正确','错误') and p['qid']!=cur['qid'] and cue(t)==target:
            old.append((gap,pos,t,p['result']=='正确'))
    if not old:return public,None
    gap,pos,t,correct=min(old)
    same=[c for _,_,h,c in old if kind(h)==kind(now)]
    brief.update(相关作答数=len(old),正确数=sum(v[-1] for v in old),距最近相关作答天数=gap/86400,
                 同题型相关历史=[sum(same),len(same)],可引用历史=[t])
    messages=copy.deepcopy(public)
    messages[1]['content']=before+'学情记录\n'+json.dumps(brief,ensure_ascii=False)+'\n'+after
    return messages,dict(pos=pos,gap_sec=gap,text=t,correct=correct,concept=target,matched=len(old))

# Separate from deployment. These are verified demonstration edits, never a look-up in live retrieval.
BRIDGE={
 31:"你之前做对了求七边形内角和的题。这次给出内角和，咱们倒着找边数。",
 163:"之前那道七边形求内角和的题你答对了，这次咱们把已知和要找的量调换一下。",
 199:"还记得七边形求内角和那道题吗？你答对了。这里把边数藏起来了，咱们倒过来想。",
 210:"你答对过一道七边形求内角和的题。这次我们要由内角和反推边数。",
 226:"之前你答对了求七边形内角和的题。这次已知和所求换了位置。",
 240:"之前有道题给了七条边，让你求内角和。这回我们从内角和倒过来找边数。",
 287:"你之前答对了求七边形内角和的题。换个方向，能从内角和找回边数吗？",
 290:"你做对过已知七条边、求内角和的题。这回七边形可以帮我们想起边数和内角和的关系。",
 291:"你之前做对过七边形求内角和的题。那时知道边数，这次知道的是什么呢？",
 324:"那道由七条边求内角和的题你答对了。咱们沿着这个关系倒过来试试。",
 327:"你之前做对过把几个带黑方块的式子相加、求方块值的题。和那道题一样，先把同一道题里的黑方块看作同一个未知数。",
 352:"你之前求七边形的内角和答对了。如果把边数空出来，给你内角和，该怎样反推呢？",
 354:"对照一下之前你做对的七边形内角和题。这次边数未知，可以把边数先记作n。",
 391:"你之前答对过一道求七边形内角和的题。那次知道边数，这次知道内角和，咱们把方向倒过来！",
 415:"之前七边形求内角和的题你做对了。这道题也要联系边数和内角和，只是求的量换了。"}
def main(tag):
    out=D/tag;out.mkdir()
    root=D/sys.argv[2];cfg=read(root/'config.json')
    assert sha(root/'candidate.jsonl')==cfg['candidate']
    fit=list(rows(root/'candidate.jsonl'))
    dev=list(rows(BASE/'matched420_bupt_20261215_r1/panel01/inputs/dev.jsonl'))
    verified={v['id']:v for v in rows(D/'增补审查.jsonl')}
    ordered={s['id'] for s in fit+dev}
    assert len(ordered)==560 and len(dev)==140 and len(fit)==420
    h={k:r for r in rows(DATA/'history_features_lastq.jsonl') if (k:=str(r['uid'])+'||'+textsha(r['question_info'])) in ordered}
    assert len(h)==560
    tok=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True)
    audit=[]; idx=[]; extra=[]
    for part,group in [('train',fit),('dev',dev)]:
        updated=[]
        for i,r in enumerate(group,1):
            k=r['id'];z=h[k];now=z['question_info']
            messages,event=add_card(now,z['history_info'],r['public'])
            new=dict(r,public=messages)
            if event and part=='train':
                v=verified[k]
                assert i==v['i'] and v['allow_if_visible'] and not v['issues']
                assert textsha(event['text'])==v['sha'] and textsha(now)==v['current_sha']
                assert all(v[key]==event[key] for key in ('pos','gap_sec','correct'))
                assert v['correct']==(i!=240) and v['qid']==('3250' if i==327 else '2201')
                extra.append(i)
                c=r['content']
                stop=c.index('，')+1
                if i in (163,199,226,324,415):stop=c.index('。')+1
                if i in (210,327,352,354):stop=c.index('！')+1
                if i in (391,287,291):stop=c.index('\n')
                if i==240:stop=c.index('？')+1
                new['content']=c[:c.index('，')+1]+BRIDGE[i]+c[stop:]
                assert '做对' not in new['content'] or v['correct']
                assert new['content'].strip()==new['content']
                p,y=train.tokens_for(tok,new)
                assert tok.decode(y[:-1])==new['content'] and y[-1]==tok.eos_token_id
                audit.append(dict(i=i,id=k,event=event,proof=v,content=new['content'],tokens=len(y),prompt=len(p)))
            if part=='dev' and event:idx.append(i)
            assert event or new==r
            updated.append(new)
        lines(out/(part+'.jsonl'),updated)
    assert set(extra)==set(BRIDGE)=={v['i'] for v in verified.values()}
    lines(out/'added.jsonl',audit)
    dump(out/'status.json',dict(train_added=extra,dev_added=idx,source=cfg['candidate'],code=sha(Path(__file__)),
           digests={p.name:sha(p) for p in out.glob('*.jsonl')},fit_overlap=[v['i'] for v in audit if v['id'] in FIT],
           state='independent input variant, not for live routing',api=0,training=0))
    print(extra,idx)
if __name__=='__main__':main(sys.argv[1])
