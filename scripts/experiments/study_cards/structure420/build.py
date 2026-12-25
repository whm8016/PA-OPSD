"""Build a train-only teaching resource. Standard library, no remote inference."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
import sys,json,re,hashlib,csv,shutil,platform,traceback
import checks
HERE=Path(__file__).resolve().parent
P=Path('outputs/pa_opsd')
D=P/'student_state_research/20261218_r1/handoff03/release'
SRC=P/'gold_evidence_first/inputs_v1/sft_memory_first.jsonl'
META=Path('data/xes3g5m/official/XES3G5M/metadata')
ROLES=Path('scripts/experiments/opd_evolution_research/equation_review/roles.tsv')
INVENTORY=P/'step_state_20261218_r1/inventory01/items.jsonl'
KEYS=D.parent.parent/'keys02/training_only.jsonl'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        for line in f:yield json.loads(line)
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def emit(p,records):
    with p.open('x',encoding='utf8') as f:
        for r in records:print(dump(r),file=f)
def spec(n,length):
    a={}
    for ln in (HERE/(n+'.psv')).read_text(encoding='utf-8-sig').splitlines():
        z=ln.split('|')
        assert len(z)==length and all(z),ln
        for k in z[0].split():
            assert k not in a,(n,k)
            a[k]=z[1:]
    return a
def cue(t):
    return re.sub(r'\s+',' ',t.replace('$','').replace('\\times','×').replace('\\div','÷').replace('\\cdots','…').replace('\\square','□')).strip()
def clean(t):
    return re.sub(r'\bquestion_\d+-image_\d+','〔图〕',cue(t))
def parse(x):
    q=re.match(r'^\[(\d+)\]',x)[1]
    tag,x=x.rsplit('知识点: ',1)
    tags,tm,v=x.strip().splitlines()
    assert v in ['结果: 正确','结果: 错误']
    return dict(q=q,t=tm.removeprefix('时间: '),right=v.endswith('正确'),tags=set(tags.split(', ')))
def extract(row):
    txt=row['messages'][1]['content']
    h,c=txt.split('### INTERACTION HISTORY\n')[1].split('### CURRENT QUESTION\n')
    hs=[parse(x) for x in re.split(r'\n\n(?=\[\d+\]\n)',h.strip())]
    c=parse(c.split('### MEMORY QUERIES')[0])
    assert not c['right'] and len(hs)==199
    return hs,c
alerts={
 **{q:'题库单选只有查看按钮，不能证实学生独立作答。' for q in ('1900','3087','3089')},
 '126':'题库把满意度最高解释为频数最高的等级，比较时需声明读法。','903':'选项共用同一张图，停用。','5812':'A/B/C 的原始图像引用相同，无法验证选项字母；仅保留判断垂高的原则。',
 '449':'三个图像选项的指针相同，停用选项判断。',
 '3500':'未明确是否要求有余数，可能选项不唯一，不做监督。',
 '2675':'题尾夹入错误算式，28不能作除以28的余数；核算基于前面的题意。',
 '3647':'题尾示例把除数取成余数27，违反严格不等式。',
 '5563':'题面尾部的算式仅将一项乘以时间；核算按两车均行驶三小时。',
 '1094':'题库解析列式得6，末句却写10。选项与复算均为6。',
 '2807':'原题为50.8，解析误作51.8。按原题枚举百分位。',
 '1072':'原文写非零整数，按小学正整数、无序拆分可得有限解；允许负数则无穷多种。',
 '1496':'旧表注明答案位置数不足。','4381':'旧表注明数量单位有歧义。'}
missing={'449','3500','903','1900','3087','3089'}
stop=missing|{'5812','449','3500','1072','1496','4381','2675','3647','5563'}
def prior_description(m):
    cond=m['condition'].replace('|',' / ')
    names='、'.join(a['role'] for a in m['sought'])
    terms='，'.join(str(a['role'])+'='+a['expression'] for a in m['givens'].values())
    roles='，'.join(k+'为'+v for k,v in m['roles'].items())
    step={'A':'让两种方案对应同一总量，核对盈亏的符号','D':'先把差和倍数关系写在同一时刻，扣除偏移后用份数差还原','S':'先确定同一时点的和与偏移，再用份数和求基准量','F':'用乘加关系和余数范围确定未知量','K':'在同一等式中同步缩放被除数和除数','H':'用和与差还原两量','T':'各量用同一基准表示后求和','P':'用两个时点相同的年龄差建立关系','G':'按相同时间间隔排列年龄','M':'用相邻时间点的年龄差还原年龄','W':'用人数换算年龄和的变化'}[m['op']]
    return [f"{roles}。{m['expression']}，{terms}（{cond}）",names,step]
def writecsv(path,header,body):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f);out.writerow(header)
        for row in body:
            out.writerow([("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v) for v in row])
def build(out):
    pack=out/'teacher_only';pack.mkdir()
    audit=out/'audit';audit.mkdir()
    inv={x['q'] for x in rows(INVENTORY)}
    t=list(rows(SRC));ex=list(map(extract,t))
    focus=spec('focus',6);hi=spec('history',4);links=spec('links',3);types=spec('types',2)
    manual={}
    for l in (HERE/'curated.psv').read_text(encoding='utf-8-sig').splitlines():
        a,b,k,common,diff,ask=l.split('|')
        assert (a,b) not in manual
        manual[a,b]=(k,common,diff,ask)
    qs={e['q'] for h,c in ex for e in h+[c]}
    assert len(t)==420 and len(qs)==5103 and qs==inv
    assert set(focus)=={c['q'] for _,c in ex} and len(focus)==112 and set(hi)<=qs
    ids={r['sample_id'] for r in t}
    assert len(ids)==420 and all(r['split']=='train' for r in t)
    old={x['question_id']:x for x in rows(D/'items.jsonl') if x['question_id'] in qs}
    state={x['sample_id']:x for x in rows(D/'states.jsonl') if x['sample_id'] in ids}
    verified={r['q']:r for r in rows(KEYS) if r['q'] in qs and r['verified']}
    assert len(verified)==477 and set(verified)=={q for q in qs if old[q]['math']}
    raw=json.loads((META/'questions.json').read_text(encoding='utf8'))
    db={q:raw[q] for q in qs}
    del raw
    roles={z[0]:z[1:] for l in ROLES.read_text(encoding='utf-8-sig').splitlines() if (z:=l.split('\t'))[0] in qs}
    derive={str(q):v for q,v in (checks.derive()|checks.extra()).items()}
    assert set(focus)|set(hi)==set(derive)|missing
    check=[];entries={};fam={};usedimg={}
    for q in sorted(qs,key=int):
        it=old[q];m=it['math'];r=db[q]
        if q in focus:
            typ,expr,goal,step,ask=focus[q]
            assert links[q][0]==typ
        elif q in hi:expr,goal,step=hi[q]
        elif m:expr,goal,step=prior_description(m)
        else:expr=goal=step=None
        if q in links and expr:fam[q]=links[q][0]
        elif m:
            if '除数' in str(m['roles']) or m['op'] in ['F','K']:fam[q]='余数'
            elif m['op'] in ['D','S','A','M','G']:fam[q]=dict(D='差倍',S='和倍',A='盈亏',G='年龄',M='年龄')[m['op']]
        status='候选索引'
        if q in verified:status='沿用旧表核验'
        if q in missing or q=='5812':status='暂停判定'
        elif q in derive:
            actual=checks.normalize(q,r)
            assert derive[q]==actual,(q,derive[q],actual)
            status='本轮核对相符'
        src='当前题逐题编码' if q in focus else '补充历史题编码' if q in hi else '原表结构' if m else '原方程候选' if q in roles else '静态索引'
        refs=re.findall(r'question_\d+-image_\d+',str([r['content'],r['options']]))
        if q in focus or q in hi or m:
            for im in set(refs):
                imf=META/'images'/(im+'.png')
                usedimg[im]=sha(imf) if imf.exists() else '缺图'
        if q in focus or q in hi or m:
            check.append(dict(q=q,kind=src,derived=derive.get(q),source_result=checks.normalize(q,r) if derive.get(q)!=None else None,legacy_verified=q in verified,status=status,warning=alerts.get(q,'')))
        entries[q]=dict(q=q,stem=cue(r['content']),options={k:cue(v) for k,v in r['options'].items()},images=refs,
            cluster=it['cluster'],paths=it['paths'],leaves=it['leaves'],family=fam.get(q),source=src,
            original_math=m,equation_supplement=roles.get(q),relation=expr,goal=goal,step=step,
            condition=types.get(q,[None])[0],question=focus[q][-1] if q in focus else None,
            status=status,warning=alerts.get(q,''),blocked=q in stop)
    save(audit/'image_hashes.json',usedimg)
    emit(audit/'answers.jsonl',check)
    shutil.copy2(D/'skills.json',pack/'skills.json')
    emit(pack/'items.jsonl',entries.values())
    writecsv(out/'01_当前题.csv',['题号','训练人数','题干','类型','结构与条件','所求','关键推理','建议追问','核查','原题问题'],([q,sum(c['q']==q for _,c in ex),entries[q]['stem'],*focus[q],entries[q]['status'],alerts.get(q,'')] for q in focus))
    rels={t:r for t,r in links.values()}
    extra={('等腰角','多边角'):'三角形的内角和为180度。多边形需先按顶点分成三角形，不能直接套等腰条件',
           ('高度','平行'):'底与高须垂直。确定底高组合后，还要按当前题意判断求面积还是求高',
           ('平行','高度'):'从对应底边和垂线的关系出发，区分垂线段的条数与长度',
           ('等腰边','三边'):'构成三角形必须满足两边和大于第三边，不能假定新题仍然等腰',
           ('平行','梯形'):'高是两平行线之间的垂直距离，梯形还要用两底的平均长度',
           ('三边','等腰边'):'候选第三边要与已知两边构成三角形，随后还须满足等腰条件'}
    for q in ('4142','2196'):
        if q in entries:fam[q]='等边角'
    for g in ['等腰角','多边角']:extra['等边角',g]='三角形内角和为180度。旧题的三个角相等，不能把三等分照搬到本题'
    edges={};logs=[];sample=[];cnt=Counter();scope=Counter()
    def relate(a,b):
        A,B=entries[a],entries[b];fa,fb=fam.get(a),fam[b]
        if a==b:return None
        if (a,b) in manual:kind,common,diff,ask=manual[a,b]
        elif b in ('1120','2679') and fa=='和倍' and A['relation']:
            kind='局部步骤'
            common='把一个量当一份，用份数和还原这一份。除法题里把除数当一份'
            diff='旧题求'+A['goal']+'，'+A['step']+'。'+('这次已知四数和，要先扣掉商和余数，代入被除数后还要处理余数偏移。' if b=='1120' else '本题恰好整除，无需额外加减余数，求和时别漏掉除数本身。')
            ask=B['question']
        elif fa==fb and A['relation']:
            exact=a in types and types[a]==types.get(b)
            kind=('同一步骤' if A['goal']==B['goal'] else '所求变化') if exact else '局部步骤'
            common=types[a][0] if exact else rels[fb]
            diff='旧题求'+A['goal']+'，'+A['step']+'。本题求'+B['goal']+'，'+B['step']+'。'
            if exact and A['goal']==B['goal']:diff='保留同一操作，重新识别本题的量。旧题为'+A['relation']+'；本题为'+B['relation']+'。'
            ask=B['question']
        elif (fa,fb) in extra and A['relation']:
            kind='局部步骤';common=extra[fa,fb]
            diff='旧题求'+A['goal']+'，本题求'+B['goal']+'。'+B['step']+'。';ask=B['question']
        else:return None
        if A['cluster']==B['cluster']:kind='同簇复现'
        if cue(A['stem'])==cue(B['stem']):kind='同簇复现'
        if A['blocked'] or B['blocked']:kind='暂停使用'
        return dict(old=a,current=b,kind=kind,shared=common,delta=diff,ask=ask,
            mode='逐对撰写' if (a,b) in manual else '规则归并',can_use=kind not in ('同簇复现','暂停使用'))
    cache={};cold=[];remaining=Counter()
    for idx,(r,(history,c)) in enumerate(zip(t,ex),1):
        b=c['q'];s=state[r['sample_id']]
        assert (s['cutoff'],s['current_question_id'])==(c['t'],b)
        seen=defaultdict(list);inc=[];strict=0
        for pos,h in enumerate(history,1):
            assert datetime.fromisoformat(h['t'])<=datetime.fromisoformat(c['t'])
            if h['t']==c['t']:cnt['tied']+=1;continue
            strict+=1
            a=h['q']
            if a==b:cnt['same_item']+=1;continue
            seen[a].append(dict(position=pos,time=h['t'],correct=h['right']))
        assert strict==s['prefix_size']
        cnt['strict']+=strict
        for ev in s['evidence']:
            h=history[ev['pos']-1]
            assert (ev['q'],ev['t'],ev['correct'])==(h['q'],h['t'],h['right']) and h['t']<c['t']
        for a,events in seen.items():
            if (a,b) not in cache:cache[a,b]=relate(a,b)
            edge=cache[a,b];A=entries[a];B=entries[b]
            if not edge:
                # Preserve broad matches separately; no label-only transfer claim.
                flag=set(A['paths'])&set(B['paths'])
                tags=history[events[0]['position']-1]['tags']&c['tags']
                if flag or tags or set(A['leaves'])&set(B['leaves']):
                    why='同完整知识路径' if flag else '共享叶标签' if set(A['leaves'])&set(B['leaves']) else '仅宽标签'
                    cold.append([idx,b,a,why,'、'.join(sorted(tags)),','.join(str(h['position']) for h in events)])
                    remaining[why]+=1
                continue
            edges[a,b]=edge
            same=len({h['correct'] for h in events})==1
            act='暂不引用' if not edge['can_use'] else '对错并存' if not same else '可作答对类比' if events[0]['correct'] else '仅作错题对照'
            logs.append(dict(row=idx,old=a,current=b,evidence=events,use=act))
            inc.append(logs[-1])
        def order(e):
            h=edges[e['old'],b]
            return (['可作答对类比','仅作错题对照','对错并存','暂不引用'].index(e['use']),h['kind']!='同一步骤',h['mode']!='逐对撰写',
                h['kind']=='局部步骤',e['evidence'][-1]['position']*-1)
        ranked=sorted(inc,key=order)
        sample.append(dict(row=idx,sample_id=r['sample_id'],current=b,cutoff=c['t'],prior=strict,
            candidate_ids=[z['old'] for z in ranked],positive=[z['old'] for z in ranked if z['use']=='可作答对类比'],
            negative=[z['old'] for z in ranked if z['use']=='仅作错题对照'],mixed=[z['old'] for z in ranked if z['use']=='对错并存']))
    emit(pack/'pairs.jsonl',edges.values());emit(pack/'evidence.jsonl',logs);emit(pack/'train420.jsonl',sample)
    writecsv(audit/'recall_only.csv',['训练行','当前题','历史题','待查原因','交集','位置'],cold)
    def line(e):
        a,b=e['old'],e['current'];A=entries[a];B=entries[b]
        return [b,a,e['kind'],e['mode'],A['stem'],B['stem'],A['relation'],B['relation'],e['shared'],e['delta'],e['ask'],A['status'],B['status']]
    writecsv(out/'02_跨题关系.csv',['当前题','历史题','关系','来源','历史题干','当前题干','旧结构','新结构','共同点','区别与步骤','本题追问','历史核查','当前核查'],map(line,edges.values()))
    writecsv(out/'03_逐人证据.csv',['训练行','当前题','历史题','用途','原位置与正误','记录时间','截止时刻'],
        ([e['row'],e['current'],e['old'],e['use'],' '.join(str(o['position'])+('对' if o['correct'] else '错') for o in e['evidence']),
        ' / '.join(o['time'] for o in e['evidence']),sample[e['row']-1]['cutoff']] for e in logs))
    writecsv(out/'04_完整420行.csv',['原训练行','当前题','严格在先数','答对候选','答错候选','冲突','当前题引导'],([s['row'],s['current'],s['prior'],*['、'.join(s[k]) or '无' for k in ('positive','negative','mixed')],focus[s['current']][-1]] for s in sample))
    hids={a for a,b in edges}
    writecsv(out/'05_相关历史题.csv',['题号','题干','来源','结构与条件','所求','步骤','核查','注意'],([a,*[entries[a][k] for k in ('stem','source','relation','goal','step','status','warning')]] for a in sorted(hids,key=int)))
    reviewed=set()
    reasons={
        '1360':'核查四格共用行列的面积关系，正方形对角线或缺图不能直接给出面积比。',
        '1116':'求正方形面积先用等长垂直对角线，旧题依赖矩形格之间的长宽比。',
        '2195':'矩形或梯形的面积条件不能确定等腰边长和三边约束。',
        '2673':'辨认形状、数图形或计算对角线乘积不足以比较拉动前后的高。',
        '1529':'原记录只有查看答案按钮，不能凭正误当作做对了推理题。',
        '2189':'宽标签运算求解不足以证明存在由比较量还原两倍量这一步。',
        '3642':'两次分配方案对齐总量，与同一对象的年龄或数量差倍关系不同。',
        '1072':'跳跃路径按次序区分，拆分需忽略加数顺序。',
        '1366':'旧题的菱形对角线不是两组对应的底和高。',
        '2284':'菱形对角线乘积的一半不能直接用于一般平行四边形的底与高。',
        '1317':'符号书写或年龄差不能直接作为提取相同乘数的先例。'}
    rejects=[]
    for i,b,a,why,tag,pos in cold:
        if why=='仅宽标签' or (a,b) in reviewed:continue
        assert entries[a]['relation'],(a,b)
        reviewed.add((a,b))
        reason=reasons.get(b)
        if b in ['4143','4145','2197','2198']:reason='都与图形有关，但面积计算或图形计数不提供等腰底角关系。'
        reason=reason or '未核实能转移同一个步骤，留作复审。'
        rejects.append([b,a,why,entries[a]['relation'],entries[b]['relation'],reason])
    writecsv(audit/'same_path_review.csv',['当前题','历史题','触发条件','旧题关系','新题关系','暂不引用理由'],rejects)
    stats=dict(path_review=len(rejects),samples=len(sample),distinct=len(qs),encountered=len(cache),current=len(focus),current_count=Counter(entries[q]['status'] for q in focus),
        old_current=sum(q in verified for q in focus),old_verified=len(verified),history=len(hids),history_status=Counter(entries[k]['status'] for k in hids),
        old_history=len(hids&set(verified)),manual_hits=sum(e['mode']=='逐对撰写' for e in edges.values()),pairs=len(edges),pair_kind=Counter(e['kind'] for e in edges.values()),
        student_pairs=len(logs),usage=Counter(l['use'] for l in logs),events=sum(len(e['evidence']) for e in logs),recall=remaining,chronology=cnt,
        with_candidates=sum(bool(s['candidate_ids']) for s in sample),positive=sum(bool(s['positive']) for s in sample),
        negative=sum(bool(s['negative']) for s in sample),either=sum(bool(s['positive'] or s['negative']) for s in sample),
        judged=len([q for q in derive if derive[q]!=None]),covered=sum(bool(e['relation']) for e in entries.values()),
        source_issues=alerts,missing_images=[im for im,v in usedimg.items() if v=='缺图'])
    save(out/'summary.json',stats)
    print(dump(stats))
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    save(out/'input_hashes.json',{str(f):sha(f) for f in [SRC,INVENTORY,KEYS,ROLES,META/'questions.json',D/'items.jsonl',D/'states.jsonl',D/'skills.json']})
    shutil.copytree(HERE,out/'code',ignore=shutil.ignore_patterns('__pycache__'))
    save(out/'config.json',dict(start=datetime.now().isoformat(),python=platform.python_version(),argv=sys.argv,api=0,gpu=False,only='sft_memory_first.jsonl'))
    try:
        build(out)
        save(out/'status.json',dict(built=True,end=datetime.now().isoformat()))
    except Exception:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        save(out/'status.json',dict(built=False))
        raise
