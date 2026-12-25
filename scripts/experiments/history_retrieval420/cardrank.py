"""Strict-past history selection. No references or labels used at retrieval time."""
from .cardpool import D,E,run,read,rows,lines,sha,dump,Path,np,fields,stem
from .audit import desc,iou
from ..study_cards.trajectory import make_card
import math,sys,random
SLOT='可引用历史'
def select(r,vec):
    now,h=r['now'],r['past']
    f=fields(now)
    orig=r['card'][SLOT]
    z=make_card(now,h)
    old=list(dict.fromkeys(a['pos'] for a in z['evidence'].values()))
    assert [h[j-1]for j in old]==orig
    cap=len(old)
    a=stem(now)
    tags=set(f['concepts'])
    n,d,c,w=desc(a,f['concepts'])
    table={}
    for j,t in enumerate(h,1):
        p=fields(t)
        gap=(f['date']-p['date']).total_seconds()
        assert gap>=0
        if gap==0 or p['result'] not in ('正确','错误'):continue
        b=stem(t)
        nn,dd,cc,ww=desc(b,p['concepts'])
        raw=sorted(tags&set(p['concepts']))
        cue=sorted(c&cc)
        fine=sorted(d&dd)
        lex=iou(w,ww)
        tag=iou(n,nn)
        bge=round(float(vec[a]@vec[b]),6)
        good=p['result']=='正确'
        # Correctness is observed; no estimate of the past solution method.
        score=tag+lex+.45*bge+.65*bool(cue)+.32*bool(fine)+.35*good+.25*math.exp(-gap/604800)
        table[j]=dict(q=p['qid'],correct=good,gap=gap,raw=raw,cue=cue,fine=fine,lex=lex,tag=tag,bge=bge,score=round(score,7))
    assert len(old)<=4 and all(j in table for j in old)
    pool=[j for j,u in table.items() if u['q']!=f['qid']]
    common=[j for j in pool if table[j]['raw']]
    eligible=[j for j in pool if table[j]['fine'] or table[j]['cue']]
    def order(js,fn):
        return sorted(js,key=lambda j:(fn(table[j]),-table[j]['gap'],j),reverse=True)
    def unique(js,limit):
        used=set();chosen=[]
        for j in js:
            if len(chosen)>=limit:break
            if table[j]['q'] in used:continue
            used.add(table[j]['q']);chosen.append(j)
        return chosen
    def rerank(js):
        latest=order([j for j in js if table[j]['correct'] and table[j]['raw']],lambda u:0)
        return latest[:1]+order(js,lambda u:u['score'])
    def add(js):
        used={table[j]['q'] for j in old}
        return old+unique([j for j in js if table[j]['q'] not in used],4-cap)
    rank=rerank(common)
    # Safe extension never removes visible records or changes the statistical pool.
    strong=[j for j in common if table[j]['cue'] or table[j]['fine']]
    choices=dict(old=old,latest=unique(order(common,lambda u:0),cap),
        lexical=unique(order(common,lambda u:u['tag']+u['lex']),cap),
        bge=unique(order(pool,lambda u:u['bge']),cap),
        balanced=unique(rank,cap),top4=unique(rank,4),
        structural=unique(rerank(eligible),4),
        append=add(rerank(strong)),append_all=add(rank))
    for js in choices.values():
        assert len(js)<=4 and all(table[j]['gap']>0 for j in js)
    return dict(split=r['split'],i=r['i'],id=r['id'],q=f['qid'],choices=choices,
        data={str(j):table[j] for j in sorted(set(sum(choices.values(),[])))})
def main(out):
    p=D/sys.argv[2]
    assert all(sha(p/k)==v for k,v in read(p/'status.json')['hashes'].items())
    vec=dict(zip(rows(E/'stems.jsonl'),np.load(E/'vectors.npy'),strict=True))
    vec.update(zip(rows(p/'extra.jsonl'),np.load(p/'extra.npy'),strict=True))
    dump(out/'config.json',dict(code=sha(Path(__file__)),pool=sha(p/'public.jsonl'),methods='old latest lexical bge balanced top4 structural append append_all',cap=4))
    panel=list(rows(p/'public.jsonl'))
    res=[select(r,vec) for r in panel]
    lines(out/'selection.jsonl',res)
    # Render shuffled pairs without source, history labels or method.
    pairs={}
    for r,m in zip(panel,res):
        if r['split']!='dev':continue
        for method in ('old','structural','append'):
            for j in m['choices'][method]:
                t=r['past'][j-1]
                pairs[(m['q'],fields(t)['qid'])]=[r['now'].split('知识点:')[0],t.split('知识点:')[0]]
    deck=list(pairs.values());random.Random(265).shuffle(deck)
    lines(out/'blinded.jsonl',deck)
    print(len(res),len(deck))
    return dict(selection=sha(out/'selection.jsonl'),n=len(res),deck=len(deck),api=0,gpu=False)
if __name__=='__main__':run(main)
