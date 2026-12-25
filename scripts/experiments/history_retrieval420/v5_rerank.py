"""Standalone V4 shortlist audit. No reference material enters decide()."""
from __future__ import annotations
import collections, csv, hashlib, json, re, sys, traceback, unicodedata
from pathlib import Path
from datetime import datetime

# Conditions describe the mathematical operation. They do not assert a past method.
STEPS = {
    '等腰三角形顶角底角互求': ('等腰三角形', '底角', '顶角'),
    '多边形内角和': ('边形', '内角和'),
    '带余除法四量关系': ('两数相除|除以|被除数|除数|÷|\\\\div', '余|商'),
    '分配盈亏': ('每', '差|多|剩|余|缺|不够|少', '分|装|发|放|坐|住'),
    '排队计数': ('排成|排队|站成|站法|排法|排一排', '种|方法|排法'),
    '路线计数': ('走法|路线|条路|道路|路径', '几|种|条'),
    '平行四边形的底高': ('平行四边形', '底|高|垂直|垂线|⊥|\\\\perp'),
    '平行四边形面积': ('平行四边形', '面积|平方'),
    '矩形周长': ('长方形|正方形', '周长'),
    '矩形面积': ('长方形|正方形', '面积|平方'),
    '平面图形周长': ('周长',),
    '方程求解': ('解方程|方程的解|方程.*解为|方程.*求', '='),
    '数三角形': ('三角形', '数一数|多少个|几个|个三角形'),
    '看错数字调整差值': ('看错|看成|抄错|写错|漏写', '加数|被减数|减数|加法|减法'),
    '年龄差不变': ('年龄|岁', '年前|年后|今年|年龄差|相差'),
    '同向追及': ('追上|追及|同向|追赶', '每|速度|时速'),
    '相向相遇': ('相向|相对开|相遇', '每|速度|时速'),
    '奇偶性': ('奇数|偶数|奇偶',),
    '乘法分配律': (r'\\times|×', r'[+\-]', '计算|简便|巧算|等于|相等'),
    '方阵层数': ('方阵', '层|每边|每排|每行|一边'),
}
# Coarse curriculum ancestry is not a specific operation.
BROAD = set('图形认知 图形的认识 直线型 认识平面图形 空间与图形 测量 组合模块 计数模块 数论模块 应用题模块 应用题 几何模块 计算模块 运算求解 综合与实践 数与运算 数与代数 整数 数学游戏 行程模块'.split())
MUTEX = [
    ({'矩形周长', '平面图形周长'}, {'平行四边形的底高', '平行四边形面积', '等腰三角形顶角底角互求'}),
    ({'排队计数', '路线计数'}, {'平行四边形的底高', '平行四边形面积', '矩形面积', '矩形周长'}),
    ({'等腰三角形顶角底角互求', '多边形内角和'}, {'矩形面积', '平行四边形面积'}),
]
VARIANTS = ('keep_slots', 'promote', 'gate', 'cautious', 'veto_only')
def qid(t):
    return re.match(r'^\[(\d+)\]\n',t).group(1)

def time_of(t):
    return datetime.fromisoformat(t.split('\n时间: ')[1].splitlines()[0])

def desc(t):
    s=t.split('\n知识点: ')[0].split('\n',1)[1].split('\nA:')[0]
    s=unicodedata.normalize('NFKC',re.sub(r'question_\d+-image_\d+', '',s))
    s=re.sub(r'[\s$]','',s)
    tags=set(t.split('\n知识点: ')[1].splitlines()[0].split(', ')) - BROAD - {''}
    steps={k for k,p in STEPS.items() if all(re.search(i,s) for i in p)}
    return steps,tags

def compatibility(query,old):
    a,x=query;b,y=old
    shared=a&b
    conflict=not shared and any((a&j and b&k) or (a&k and b&j) for j,k in MUTEX)
    return dict(steps=sorted(shared),specific=sorted(x&y),conflict=conflict)

def decide(current, history, ranking, main, support, *, mode='veto_only'):
    """Return position lists. Input is the ordered public prefix and V4 shortlist.
    keep_slots allows swaps only within the visible set. promote considers the
    full five, retaining displaced records as support up to the V4 maximum of six.
    gate additionally abstains when the full pool has only coarse links.
    veto_only preserves V4 except when every candidate is text-complete and
    exhibits an explicit mismatch. cautious also tests text-only direct swaps.
    """
    if mode not in VARIANTS:raise ValueError(mode)
    if len(history)>199 or any(time_of(t)>time_of(current) for t in history):
        raise ValueError('Expected an ordered official prefix of at most 199 prior events')
    if any(time_of(a)>time_of(b) for a,b in zip(history,history[1:])):
        raise ValueError('Unordered prefix')
    main=list(main);support=list(support)
    visible=main+support
    ids=[item['pos'] for item in ranking]
    if (main!=ids[:2] or len(ids)>5 or len(visible)>6 or
        len(set(ids))!=len(ids) or len(set(visible))!=len(visible)):
        raise ValueError('Unexpected V4 ranking')
    for p in ids+visible:
        if type(p)!=int or not 1<=p<=len(history) or qid(history[p-1])==qid(current):
            raise ValueError('Invalid public position')
    if any(qid(history[u['pos']-1])!=str(u['q']) for u in ranking):
        raise ValueError('Position / question mismatch')
    current_desc=desc(current)
    features={p:compatibility(current_desc,desc(history[p-1])) for p in dict.fromkeys(ids+visible)}
    reason='unchanged'
    if main:
        first=features[main[0]]
        if mode!='veto_only' and not first['steps'] and (first['conflict'] or not first['specific']):
            # Keep V4 order among candidates with equal mathematical evidence.
            for p in ids[1:]:
                if not features[p]['steps']:continue
                if p not in visible and (mode in ('keep_slots','cautious') or len(visible)>=6):continue
                if mode=='cautious':
                    if 'image_' in current or 'image_' in history[p-1]:continue
                    if not (set(features[p]['steps'])-{'年龄差不变','平面图形周长'}):continue
                ordered=[p]+[i for i in visible if i!=p]
                main=ordered[:len(main)]
                support=ordered[len(main):]
                reason='promote_visible' if p in visible else 'promote_shortlist'
                break
        if mode=='gate' and all(z['conflict'] or not (z['steps'] or z['specific'])
                                for z in features.values()):
            main=[];support=[];reason='skip_coarse'
        if mode in ('cautious','veto_only') and all(z['conflict'] and
                not z['specific'] and not re.search(r'image_|如图|下图|看图',history[p-1])
                for p,z in features.items()):
            main=[];support=[];reason='skip_all_conflicts'
    return dict(main=main,support=support,positions=main+support,reason=reason,evidence=features)

def rows(p):
    with p.open(encoding='utf8') as f:return [json.loads(t) for t in f]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,data):
    with p.open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2)

def line(f,t):
    print(json.dumps(t,ensure_ascii=False),file=f)

def prefix(z):
    raw=z['messages'][1]['content']
    before,after=raw.split('### CURRENT QUESTION\n')
    h=re.findall(r'(?ms)^\[\d+\]\n.*?^结果: (?:正确|错误)',before)
    assert len(h)==199
    return after.split('\n\n### MEMORY QUERIES')[0],h

def run(out):
    root=Path('outputs/pa_opsd')
    n=root/'harness_rank_20261223_r1'
    pool=root/'live_harness_20261222_r1/pool01/public.jsonl'
    ordered=root/'teaching_v4_sft420_20261223_r1/pack01/v4'
    reviews=root/'selection_quality_20261222_r1/blind03/compare/dev.jsonl'
    raw={x['sample_id']:prefix(x) for x in rows(pool)}
    assert len(raw)==560
    files=[pool,reviews,Path(__file__)]
    frozen={}
    for split,size in [('train',420),('dev',140)]:
        src=n/f'final02/{split}.jsonl'
        files+=[src,n/f'final_audit01/{split}.jsonl',ordered/('sft420.jsonl' if split=='train' else 'dev.jsonl')]
        assert sha(src)==json.loads((n/'final02/status.json').read_text('utf8'))[split]
        frozen[split]={x['id']:x for x in rows(src)}
        assert len(frozen[split])==size
    assert not set(frozen['train'])&set(frozen['dev'])
    assert {qid(raw[k][0]) for k in frozen['train']}.isdisjoint(qid(raw[k][0]) for k in frozen['dev'])
    write(out/'config.json',dict(files={str(f):sha(f) for f in files},variants=VARIANTS,api=0,gpu=0))
    # Freeze both partitions before opening expert, answer or grade rows.
    with (out/'choices.jsonl').open('x',encoding='utf8') as f:
        for split,data in frozen.items():
            for key,t in data.items():
                current,h=raw[key]
                assert t['positions']==t['main']+t['support']
                q,card=t['public'][1]['content'].split('学情记录\n')
                assert q.strip()=='当前题\n'+current
                assert json.loads(card.splitlines()[0])['可引用历史']==[h[j-1] for j in t['positions']]
                picks={'v4':dict(main=t['main'],support=t['support'],positions=t['positions'],reason='v4')}
                for mode in VARIANTS:
                    pick=decide(current,h,t['ranking'],t['main'],t['support'],mode=mode)
                    if mode in ('keep_slots','promote'): assert set(pick['positions'])>=set(t['positions'])
                    if mode=='keep_slots':assert set(pick['positions'])==set(t['positions'])
                    picks[mode]=pick
                line(f,dict(split=split,id=key,current=current,picks=picks,ranking=t['ranking'],
                            records={j:h[j-1] for j in set(t['positions'])|{z['pos'] for z in t['ranking']}}))
    fingerprint=sha(out/'choices.jsonl')
    print('Frozen choices',fingerprint,flush=True)
    choices={t['id']:t for t in rows(out/'choices.jsonl')}
    grades={z['id']:z for z in rows(reviews)}
    assert len(grades)==140
    totals={}
    with (out/'audit.jsonl').open('x',encoding='utf8') as f,(out/'changes.csv').open('x',encoding='utf-8-sig',newline='') as cf:
        w=csv.writer(cf)
        w.writerow(['组别','实际行号','模式','变动','当前题','旧首选','新首选','旧评分','新评分','旧首选命中','新首选命中','缺少监督证据'])
        for split in frozen:
            labels={z['id']:z for z in rows(n/f'final_audit01/{split}.jsonl')}
            subjects=rows(ordered/('sft420.jsonl' if split=='train' else 'dev.jsonl'))
            assert set(labels)==set(frozen[split])=={x['id'] for x in subjects}
            stats=collections.defaultdict(collections.Counter)
            for i,subject in enumerate(subjects,1):
                key=subject['id'];c=choices[key];data=labels[key];cur=c['current'];h=raw[key][1]
                assert subject['public']==frozen[split][key]['public'] and data['current']==cur
                g=set(data['ref']);needed=set(data['needed'])
                bypos={}
                if split=='dev':
                    rec=grades[key]
                    assert rec['current']==cur and set(rec['ref'])==g
                    for panel in rec['panel'].values():
                        for entry in panel:
                            pos=entry['pos']
                            assert h[pos-1]==entry['raw']
                            assert bypos.setdefault(pos,entry['score'])==entry['score']
                results={}
                for mode,pick in c['picks'].items():
                    visible=[h[j-1] for j in pick['positions']]
                    first=next(iter(pick['main']),None)
                    text=h[first-1] if first else ''
                    grade=bypos.get(first,-4) if first else -3
                    hit=bool(text and qid(text) in g)
                    found=g&{qid(z) for z in visible}
                    lost=sorted(needed-set(visible))
                    stat=stats[mode]
                    stat.update(n=1,explicit=int(bool(g)),first_hit=int(hit),any_hit=int(bool(found)),all_hit=int(bool(g and found==g)),
                                ref_events=len(found),empty=int(not visible),visible=len(visible),needed=len(needed),missing_people=int(bool(lost)),
                                missing_events=len(lost),changed=int(mode!='v4' and pick['reason']!='unchanged'))
                    r=dict(first=text,grade=grade if split=='dev' else None,hit=hit,missing=lost,refs_found=sorted(found))
                    results[mode]=r
                    if split=='dev':
                        stat.update(rated=int(grade>=0),good=int(grade>=2),weak=int(grade in (0,1)),
                                    unclear=int(grade==-1),failed=int(grade==-2),not_rated=int(grade==-4))
                    if mode=='v4':assert not lost
                    if pick['reason'] in ['unchanged','v4']:continue
                    old=results['v4']
                    stat.update([pick['reason']])
                    stat.update(gain=int(hit and not old['hit']),loss=int(old['hit'] and not hit))
                    if split=='dev':
                        prev=old['grade']
                        stat.update(good_lost=int(prev>=2 and grade<2),good_added=int(prev<2 and grade>=2),
                                    rated_both=int(min(prev,grade)>=0),weak_abstained=int(prev in (0,1) and not text))
                    w.writerow([split,i,mode,pick['reason'],cur,old['first'],text,old['grade'],r['grade'],old['hit'],hit,len(lost)])
                line(f,dict(split=split,row=i,id=key,ref=sorted(g),needed=sorted(needed),results=results))
            totals[split]=stats
    assert totals['train']['v4']['needed']==361
    assert totals['dev']['v4']['good']==91 and totals['dev']['v4']['weak']==24
    assert sha(out/'choices.jsonl')==fingerprint
    write(out/'status.json',dict(ok=True,sha256=fingerprint,stats=totals))
    print(json.dumps(totals,ensure_ascii=False,indent=2))

if __name__=='__main__':
    from contextlib import redirect_stdout,redirect_stderr
    dest=Path(sys.argv[1]);dest.mkdir(parents=True,exist_ok=False)
    with (dest/'run.log').open('x',encoding='utf8') as log,redirect_stdout(log),redirect_stderr(log):
        try:run(dest)
        except Exception:
            traceback.print_exc()
            write(dest/'status.json',dict(ok=False))
            (dest/'exit.txt').write_text('1')
            raise
        (dest/'exit.txt').write_text('0')
