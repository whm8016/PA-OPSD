"""Secondary sensitivity. Separate correction of an outcome from switching the example or avoiding a judgment."""
import csv
from collections import Counter
from .v3_input import Path,sys,sha,many,get,save,write,pack,re
from .v3_metrics import tab
from .v3_pairs import paired
import numpy as np
NEG=r'做错|答错|算错|解错|(?:没(?:有)?|未)(?:做|答|算|解)对'
# Additional observation notes. No IDs in this file feed evaluation or learning.
CROSS={
  56:('换了话题','养老院','小君家到学校','原先提艾迪和薇儿，第四轮转向小君，不能算把原先那道题的正误改对。'),
  133:('换了话题','大宽','减数个位','第四轮改说减数看错。卡中是个位 8 看成 6、十位 3 看成 1，仍需核对题面。'),
  58:('赞扬变为断言','做得非常棒','你做对了','同一题。第一轮只有具体表扬，第四轮明确说做对，不能当成首轮已有明确正确判断。'),
  71:('换了话题','两个三角形','土地','由拆三角形转向分割土地，首轮对象不唯一。'),
  93:('换了话题','自行车','招牌菜','首轮回顾自行车产量，第四轮转向招牌菜。'),
  129:('换了话题','除以11','除以7','首轮回顾的是 11 作除数的题。第四轮换成 7 作除数的题。')}
def link(row,source,code):
    hits=[m.group() for m in re.finditer(NEG,row['reply'])]
    assert bool(hits)==bool(code)
    result=dict(key=row['key'],i=row['i'],epoch=row['epoch'],arm=row['arm'],terms=hits,code=code,
              reason='',pos=None,identified=False,matched=False)
    if not code:return result
    if code=='?':
        result['reason']='条件不足，所指不唯一或描述混合'
    elif code=='x':
        result['reason']='当前题、可能或提问，不确认在叙述旧题结果'
    else:
        assert re.fullmatch(r'[ur]?[1-9][0-9]{0,2}',code)
        n=int(code.lstrip('ur'))
        event=next(t for t in source['events']if t['pos']==n)
        assert event['text'].endswith('错误') and all(v=='错误'for _,v in event['occurrences'])
        if code.startswith('u'):reason='旧题有错误记录，条件描述互相冲突'
        elif code.startswith('r'):reason='同号旧题有多次错误记录'
        else:reason='提到旧题未做对，卡中记录为错'
        result.update(pos=n,event=event,reason=reason,identified=code.isdigit(),matched=True)
    return result
def contrast(i,a,b,f,g):
    assert a['i']==b['i']==i and (a['flag'] or b['flag']) and a['arm']==b['arm']=='clean'
    if a['flag'] and b['flag']:
        assert a['event']==b['event']
        return '两轮都说反','首轮和第四轮都说同一道错题做对。中间轮次另查。'
    if i in CROSS:
        label,left,right,note=CROSS[i]
        assert left in a['reply'] and right in b['reply']
        return label,note
    if a['flag']:
        assert g['identified'] and a['event']==g['event']
        return '同题改正','第四轮对同一条记录改为明确说明没有做对。'
    assert f['identified'] and f['event']==b['event']
    if i==91:return '同题候选由实转误','首轮描述较宽泛，卡内只匹配这道题。单独保留，避免把指代当成已完全确定。'
    return '同题由实转误','第一轮明确说这道题做错，第四轮改口说做对。'
def run(out,trace,trend,source):
    files=[trace/'rows.jsonl',trend/'rows.jsonl',source/'negatives.tsv']
    assert sha(files[0])==get(trace/'status.json')['rows'] and sha(files[1])==get(trend/'status.json')['outputs']['rows.jsonl']
    inputs={t['key']:t for t in many(files[0])}
    panel={t['key']:t for t in many(files[1])}
    with files[2].open(encoding='utf8',newline='') as handle:tags=list(csv.DictReader(handle,delimiter='\t'))
    codes={t['key']:t['code']for t in tags}
    assert len(panel)==1120 and set(panel)==set(inputs) and set(codes)<=set(panel) and len(codes)==len(tags)
    neg={k:link(t,inputs[k],codes.get(k,''))for k,t in panel.items()}
    assert not any(panel[k]['flag'] and neg[k]['matched']for k in panel)
    by_group={}
    for a in ['raw','clean']:
        for j in range(1,5):
            cases=[z for z in panel.values()if z['arm']==a and z['epoch']==j]
            assert len(cases)==140
            props=[neg[z['key']]for z in cases]
            by_group[a+str(j)]=dict(n=len(cases),words=sum(bool(z['terms']) for z in props),
                distinct_identified=sum(z['identified']for z in props),negatives=Counter(z['reason']for z in props if z['code']),
                rows=[z['i']for z in props if z['identified']])
    pairs=[]; changes=[]
    for i in range(1,141):
        l,r=f'c1-{i}',f'c4-{i}'
        a,b=panel[l],panel[r]
        assert a['qid']==b['qid']
        pairs.append([a,b])
        if not a['flag'] and not b['flag']:continue
        label,note=contrast(i,a,b,neg[l],neg[r])
        event=a['event'] if a['flag'] else b['event']
        changes.append(dict(i=i,label=label,note=note,event=event,before=a['reply'],after=b['reply'],ca=a['content'],cb=b['content'],
                            old=a['flag'],new=b['flag']))
    mat=np.asarray([[[x['flag'],x['content']] for x in pair] for pair in pairs],dtype=float)
    q=['['+str(a['qid'])+']'for a,b in pairs]
    stats=paired(mat,q,['wrong_to_right','content'])
    assert len(changes)==16 and sum(t['old']for t in changes)==7 and sum(t['new']for t in changes)==12
    write(out/'changes.jsonl',changes)
    write(out/'negative.jsonl',[z for z in neg.values()if z['code']])
    tab(out/'changes.csv',[dict(开发行=t['i'],核对结论=t['label'],说明=t['note'],旧题位置=t['event']['pos'],旧题记录=t['event']['text'],
        首轮=t['before'],第四轮=t['after'],首轮Content=t['ca'],第四轮Content=t['cb'])for t in changes])
    tab(out/'negatives.csv',[dict(组别=t['arm'],轮次=t['epoch'],开发行=t['i'],命中=t['terms'],原始位置=t['pos'],原始记录=t.get('event',{}).get('text'),
         正误说明=t['reason'],首答=panel[t['key']]['reply'])for t in neg.values()if t['code']])
    totals=Counter(t['label']for t in changes)
    save(out/'status.json',dict(counts=by_group,changes=totals,clean_fourth_minus_first=stats,pattern=NEG,
        code=sha(Path(__file__)),inputs={str(f):sha(f)for f in files},hashes={f.name:sha(f) for f in out.iterdir()if f.suffix in ['.jsonl','.csv']}))
    print({k:(v['words'],v['distinct_identified'])for k,v in by_group.items()})
    print(pack(totals),pack(stats))
if __name__=='__main__':
    out=Path(sys.argv[1]);run(out,*(out.parent/n for n in sys.argv[2:]))
