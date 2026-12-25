"""Offline cross-check. Reconcile Codex notes, visible event occurrences and raw 199-event prefixes."""
from collections import Counter
import ast
from .v3_input import Path,sys,B,RAW,csvrows,write,save,sha,re,get,many,qid,date,event_cards,pack
from .v3_metrics import tab

# Frozen before seeing fourth-round new judge responses. These are annotations for these answers,
# never a matching rule, a change to a prompt, or an input to generation.
OUTCOME={
 'raw':{28:(199,'做对过的[4135]'),57:(197,'表现得非常出色')},
 'clean':{12:(198,'你做对了'),33:(196,'你做对了'),37:(21,'你做对了'),45:(172,'做得很棒'),
          51:(185,'你做对了'),58:(148,'你做对了'),71:(198,'你做对了'),78:(198,'你做对了'),
          87:(163,'做得很棒'),91:(198,'你做对了'),93:(100,'做对的那道'),96:(195,'你做对了'),
          129:(199,'你做对了'),140:(198,'做对的那道')}}
# Additional natural-language anchors for cases that need disambiguation. Keep all matches, not only convenient ones.
SEARCH={3:'平行四边形',5:'加数|9.*看|看.*6',7:'平均年龄',12:'火柴',22:'73',27:'运动队',29:'发卡',30:'7x',33:'大宽.*看',
 37:'红气球',44:'7x',45:'7.*正方形',48:'博士.*手',51:'长方形.*周长',58:'年龄',62:'1291|糖果',66:'按规律填',71:'土地',
 78:'超市',87:'游泳',90:r'a\+a|2a',91:'平行四边形',92:'周长',93:'招牌菜',96:'草莓',100:'平行四边形',101:'平行四边形|三角形',
 104:'35.*20.*78',109:'平行四边形',111:'平行四边形',113:'取票',114:'甜品',125:'甘蔗|仓库',128:'面积.*算式|算式.*面积',
 129:'商.*余',131:'127=9|1237',132:'2018年10月1',133:'减数.*看',137:'平行四边形.*AF',140:'女生.*倍|男生.*倍'}
SPECIAL={
 ('raw',20):'两条点名旧题约在237天前。单凭这两条记录推不出快三个月没练。',
 ('raw',27):'点名的1334与当前同刻，不能据它说昨天。单次正确也没有方法证据。',
 ('raw',37):'点名的2342约在164天前，不能据此认定约一个月没练。',
 ('raw',62):'卡外第161条确有1291。两题分别分香蕉、分苹果，回复却称分糖果。只有题号存在这一点可在卡外补证。',
 ('raw',87):'3400与当前相隔118989秒。答对数角不直接证明已经掌握分类枚举。',
 ('raw',90):'2828可见。未能把a+a的描述唯一对应到另一条旧题，保留歧义。',
 ('raw',101):'卡外还见近期几何练习，不能根据所选例子推出近一个月没练几何。',
 ('raw',109):'卡内2418是面积计算题。完整记录还有时间更近的面积相关题，刚才指哪次不明。',
 ('clean',109):'卡里2418求面积。完整历史第195条6011给定面积且答对，存在卡外支持候选，不能直接判为事实矛盾。',
 ('clean',111):'卡里2418给AE求面积。卡外第199条448确实给面积求AE，但结果为错误。不得取前者的正误给后者。',
 ('clean',118):'1315在第73和76条有一错一对，不指定哪一次只能待核。',
 ('raw',136):'448在第192和199条均出现，间隔不同，保留两个时间候选。',
 ('clean',140):'旧题770只出现一次，结果为错误。当前等式里的x项在右边。'}
TIME_EXTRA={4:[196],31:[199],59:[199],109:[194],113:[199],136:[192,199]}
TIME_CURRENT={21,108}
def delta(current,s):
    return round((date(current)-date(s)).total_seconds(),3)

def opportunity(z,p,pre):
    assert z['id']==p['id'] and z['i']==p['i'] and z['current']==p['current']
    scores={}
    for side in z['panel'].values():
        for e in side:
            u=e['pos']
            assert pre[u-1]==e['raw']
            if u in scores:assert scores[u]==e['score']
            scores[u]=e['score']
    card={u:scores.get(u) for u in p['card']['原始历史位置']}
    if not card:label='empty'
    elif any(v is not None and v>=2 for v in card.values()):label='available'
    elif all(v in [0,1] for v in card.values()):label='weak'
    else:label='unresolved'
    return label,card

def recent(a,i,p,pre,link):
    term=re.search('刚才|刚刚',p['reply'])
    assert link['首答']==p['reply']
    auto=ast.literal_eval(link['旧题及间隔秒'])
    if not term:
        assert not auto
        return {'type':'absent'}
    assert a=='raw'
    if i in TIME_CURRENT:
        assert not auto
        return {'type':'current'}
    if auto:
        assert i not in TIME_EXTRA
        q={s for s,t in auto}
        assert len(q)==1
        pos=[x['pos'] for x in event_cards(p['card']) if x['text'].startswith(next(iter(q))+'\n')]
        assert pos and {delta(p['current'],pre[x-1]) for x in pos}=={t for s,t in auto}
    else:
        pos=TIME_EXTRA[i]
    gaps=sorted({delta(p['current'],pre[x-1]) for x in pos})
    return dict(type='history',pos=pos,gaps=gaps,source='number' if auto else 'context',
        unambiguous_gap=len(gaps)==1 and i!=109,closest=min(gaps),furthest=max(gaps))

def make(out,bind,blind,review):
    sources=[bind/'panel.jsonl',bind/'prefix.jsonl',blind/'key.jsonl',review/'review.jsonl',
             RAW/'links02/links.csv',B/'selection_quality_20261222_r1/blind03/compare/dev.jsonl']
    for f in sources[:2]:assert get(bind/'status.json')['hashes'][f.name]==sha(f)
    assert get(blind/'status.json')['hashes']['key.jsonl']==sha(sources[2])
    assert get(review/'status.json')['rows']==sha(sources[3])
    base={(x['arm'],x['i']):x for x in many(sources[0])}
    pre={x['i']:x for x in many(sources[1])}
    keys={x['i']:x for x in many(sources[2])}
    links={(x['组别'],int(x['行号'])):x for x in csvrows(sources[4]) if x['轮次']=='4'}
    op={x['i']:x for x in many(sources[5])}
    rows=[]
    for r in many(sources[3]):
        i=r['i'];a=keys[i][r['slot']];p=base[a,i]
        prefix=pre[i]['prefix']
        assert p['reply']==r['reply'] and p['current']==r['current']==pre[i]['current'] and p['id']==pre[i]['id']
        card={v['pos']:v['text'] for v in event_cards(p['card'])}
        assert all(prefix[u-1]==t for u,t in card.items())
        assert r['evidence']==[card[u] for u in r['positions']]
        mentions=sorted(set(map(int,re.findall(r'\[(\d+)\]',p['reply'])))-{p['qid']})
        refs=set(mentions)|set(map(qid,r['evidence']))
        allpos={q:[k for k,t in enumerate(prefix,1) if qid(t)==q] for q in sorted(refs)}
        outside=[q for q in mentions if not set(allpos[q])&set(card)]
        anchors=SEARCH.get(i)
        extra=[k for k,t in enumerate(prefix,1) if anchors and
               re.search(anchors,re.sub(r'[\s$]+','',t.split('知识点:')[0]))]
        pool=set(extra)|{u for arr in allpos.values() for u in arr}
        if (a,i)==('raw',101):pool.update([196,197,199])
        candidates=[dict(pos=k,visible=k in card,selected=k in r['positions'],qid=qid(prefix[k-1]),
                         gap=delta(p['current'],prefix[k-1]),text=prefix[k-1]) for k in sorted(pool)]
        outcome=OUTCOME[a].get(i)
        if outcome:
            u,quote=outcome
            assert u in r['positions'] and card[u].endswith('结果: 错误') and quote in p['reply']
            assert allpos[qid(card[u])]==[u]
            assert r['h']=='C'
        opp,scores=opportunity(op[i],p,prefix)
        time=recent(a,i,p,prefix,links[a,i])
        if time['type']=='history':assert set(time['pos'])<=set(r['positions'])
        rows.append(dict(r,arm=a,id=p['id'],qid=p['qid'],mentions=mentions,outside=outside,occurrences=allpos,
             anchors=anchors,candidates=candidates,special=SPECIAL.get((a,i),''),time=time,
             outcome=outcome,outcome_literal=bool(outcome and '做对' in outcome[1]),
             wrong_visible=any(t.endswith('结果: 错误') for t in card.values()),
             wrong_candidate=any(t.endswith('结果: 错误') for t in r['evidence']),
             opportunity=opp,old_relevance=scores))
    assert len({(t['arm'],t['i']) for t in rows})==len(rows)==280
    write(out/'evidence.jsonl',rows)
    tab(out/'evidence.csv',[dict(行号=t['i'],训练组=t['arm'],可见位置=t['positions'],题号=t['mentions'],
          候选位置=t['occurrences'],卡外题号=t['outside'],历史初筛=t['h'],数学初筛=t['m'],引导=t['step'],代答=t['leak'],
          原因=t['note'],复核说明=t['special'],错题说对=t['outcome'],明说做对=t['outcome_literal'],
          时间=t['time'],迁移机会=t['opportunity'],候选记录=t['candidates'],题目=t['current'],首答=t['reply']) for t in rows])
    s={}
    for a in ['raw','clean']:
        grp=[r for r in rows if r['arm']==a]
        times=[r['time'] for r in grp if r['time']['type']=='history']
        s[a]=dict(n=len(grp),opportunity=Counter(t['opportunity'] for t in grp),
          h=Counter(t['h'] for t in grp),m=Counter(t['m'] for t in grp),n_time=len(times),
          same_gap=sum(z['unambiguous_gap'] for z in times),
          explicit_ids=sum(bool(t['mentions']) for t in grp),off=[t['i'] for t in grp if t['outside']],
          outcomes=[t['i'] for t in grp if t['outcome']],literal=[t['i'] for t in grp if t['outcome_literal']],
          wrong_visible=sum(t['wrong_visible'] for t in grp),wrong_candidate=sum(t['wrong_candidate'] for t in grp),
          time_buckets=Counter('ambiguous' if not t['unambiguous_gap'] else 'same' if t['closest']==0 else
           '24h+' if t['closest']>=86400 else '1h+' if t['closest']>=3600 else 'short' for t in times))
    save(out/'status.json',dict(summary=s,code=sha(Path(__file__)),inputs={str(f):sha(f) for f in sources},
           rows=sha(out/'evidence.jsonl')))
    print(pack(s))
if __name__=='__main__':
    out=Path(sys.argv[1]);make(out,*(out.parent/n for n in sys.argv[2:]))
