"""A versioned, answer-free table derived only from static question content."""
from common import *
from algebra import NAMES,MATH_OP,calc
from collections import Counter,defaultdict
sys.path.insert(0,str(ROOT))
from scripts.experiments.study_cards.math_state.common import stem,template
from scripts.experiments.study_cards.math_state.history import components
VER='lt-static-20261218.2'
BUILT='human_read_by_codex_single_pass'
Q={
 'bind':'给对象、时间与单位配对','align':'先把条件变为同一时刻、单位或分组','same_total':'两方案表示同一总量',
 'signed':'区分盈、平、亏','pack':'将空组或不足一组换成缺少的物品数','segments':'按基准量校正例外对象',
 'gap_ratio':'用差联系两个倍数量','sum_ratio':'用和联系两个倍数量','sum_gap':'由和与差还原两量','triple':'把三量都表示到同一基准',
 'offset':'处理倍数以外的多、少量','remainder':'用被除数、除数、商和余数的等式','bound':'用余数的整数界判极值',
 'scaled':'判断同比放大时商与余数的变化','age_gap':'年龄差恒定','age_sum':'按人数计算年龄和变化','age_mid':'按等距时间还原年龄',
 'two_time':'用两个时间点的比例','transfer':'追踪内部转移前后的总量或差','return':'回到题目所问的另一时点、总量、差或改变量',
 'algebra':'显式列带未知量的等式','parts':'用份数或差额进行算术还原','substitute':'以已知数据代入关系',
 'multiplicity':'按题面顺序输出多项','selection':'辨认候选表达式或选项','diagram':'绘制线段图','read_image':'从图中读取数量和单位','verify':'用原约束检查'}
FIX={
'1289':'前三天','5203':'前三天','1733':'三折与四折','4827':'三折','7481':'三人','2970':'两次相反方向的双端增减','2976':'两次相反方向的双端增减',
'4613':'平角为180度','401':'三人','773':'三年前','1241':'三年后','1243':'四人','1244':'三人','2192':'五年后','2821':'四岁',
'3064':'三人且父母同岁，父母共用一个填空','4344':'四人','4386':'三人','4948':'三年后','6150':'三人','7139':'五年后','7217':'三人',
'7428':'左下标注31枝，右侧4只花瓶','7429':'盒面30个，衣服前襟4颗扣子'}

def classify(r):
    op=r['op'];stage=r['stage'];v=r['param'];gs=r['goal']
    def role(g):
        if op=='A':return {'n':'份数或基准尺度','t':'总量'}[g]
        if op in ('F','K'):return r['obj'][g]
        if op=='M':return '中间年龄'
        if op=='W' or stage=='求年数':return '间隔年数'
        if stage=='求转移':return '转移量'
        letters=re.findall('[blh]',g)
        if len(letters)>1:
            return '合计' if '+' in g[:3] else '差量'
        k=letters[0]
        name={'b':'基准量','l':'倍数量','h':'第二关联量'}[k]
        if op in ('H','G'):name='较小量' if k=='b' else '较大量'
        if op=='T':name='基准量' if k=='b' else '关联量'
        if op in ('S','D') and stage in ('带余','带余缩放','整除商','已知除数'):name=r['obj'][k].replace('原','').replace('甲','').replace('乙','')
        return name if g==k else ('回推或平移'+name)
    goal=[role(g) for g in gs]
    if op=='A':
        def sign(s):return '+' if calc(s)>0 else ('-' if calc(s)<0 else '0')
        style=''.join(sorted([sign(v['r']),sign(v['s'])]))
    elif op in ('S','D','T','P'):
        style=','.join('正' if calc(v[h])>0 else ('负' if calc(v[h])<0 else '零') for h in ('e','f') if h in v)
    else:style='标准'
    simple=stage in ('直接','指定方程','指定线段图','选式')
    condition=(stage if not simple else '直接')+'|'+style
    return goal,condition

def qroutes(r,kind):
    op=r['op'];stage=r['stage'];v=r['param'];gs=r['goal']
    core={'A':['same_total','signed'],'D':['gap_ratio'],'S':['sum_ratio'],'T':['triple'],'H':['sum_gap'],
        'G':['age_gap','age_mid'],'M':['age_gap','age_mid'],'W':['age_sum'],'P':['age_gap','two_time'],
        'F':(['remainder'] if 'n' in gs or stage=='直接' or stage.startswith('读图') else [])+(['bound'] if stage!='直接' else []),'K':['scaled']}[op]
    steps=['bind']
    if stage not in ('直接','指定方程','指定线段图','选式','等龄三段','等龄两段','同比放大','最大余数','最小除数','双时倍','合计增长','距今'):steps.append('align')
    if '空组' in stage or '增减组' in stage:steps+=['pack']
    if '分段' in stage:steps+=['segments']
    if '转移' in stage:steps+=['transfer']
    if '带余' in stage or stage in ('已知除数','整除商'):steps+=['remainder']
    if stage=='带余缩放':steps+=['scaled']
    if r['ctx']=='年龄' and op in ('S','T','H') and stage in ('年龄移时','增长人数不同'):steps+=['age_sum']
    if stage in ('年龄差不变','求年数') or stage=='年龄移时' and op in ('D','H'):steps+=['age_gap']
    if stage=='指定线段图':steps+=['diagram']
    if stage.startswith('读图'):steps.insert(0,'read_image')
    if op=='F' and 'bound' in core and not stage.startswith('读图'):core=['bound']+[x for x in core if x!='bound']
    steps+=core
    if op in ('S','D','T','P') and any(calc(v[h])!=0 for h in ('e','f') if h in v):steps+=['offset']
    end=[]
    if any(g not in r['obj'] for g in gs) or (op=='A' and 't' in gs):end+=['return']
    if len(gs)>1:end+=['multiplicity']
    if kind=='单选':end+=['selection']
    end+=['verify']
    methods=['algebra','parts']
    if stage=='指定方程':methods=['algebra']
    if op in ('F','K'):methods=['substitute']
    def path(method):
        used=steps+[method]+end
        assert set(used)<=set(Q)
        # Routes are explicit examples; an omitted skill is absent only from this declared route.
        return dict(method=method,steps=list(dict.fromkeys(used)),q=''.join('1' if k in used else '0' for k in Q))
    return list(map(path,methods))

def structure(r,kind):
    labels,cond=classify(r);routes=qroutes(r,kind)
    def desc(g,label):
        unit='年' if label=='间隔年数' else r['unit'].get(g,next(iter(r['unit'].values())))
        return dict(expression=g,role=label,unit=unit)
    return dict(op=r['op'],relation=NAMES[r['op']],expression=MATH_OP[r['op']],roles=r['obj'],units=r['unit'],
        context=r['ctx'],context_group=r['domain'],conversion=r['stage'],condition=cond,
        givens={k:dict(role=r['param_name'][k],expression=v) for k,v in r['param'].items()},
        sought=[desc(x,y) for x,y in zip(r['goal'],labels)],goal_key=labels[0] if len(labels)==1 else None,
        strategies=routes,all_methods='unknown',special_evidence=FIX.get(r['q']))

def run(out,formula='formula02'):
    bank=BASE/'routes01/items.jsonl';m=source(formula)
    checkfile(bank,read(source('lock01')/'inputs.json')[str(bank.relative_to(ROOT))])
    assert not read(m/'summary.json')['issues']
    assert set(v['q'] for v in read(m/'summary.json')['nonliteral'])==set(FIX)
    assert {v['q'] for v in read(m/'summary.json')['choice_review']}=={'419','421'}
    script=ROOT/'scripts/experiments/study_cards/math_state'
    sign(out,[bank,m/'samples.jsonl',source('shortlist01')/'samples.jsonl',script/'history.py',script/'common.py'])
    lookup={v['q']:v for v in rows(m/'samples.jsonl')}
    data={v['q']:v for v in rows(bank)}
    assert len(data)==7652 and len(lookup)==875
    items={}
    for q,v in data.items():
        text=stem(v['stem'])
        items[q]=dict(template=template(text),body=text,group='all',split='static')
    # Static, label-free cataloguing. Never include observed frequency, training membership or old math.
    grp=components(items)
    compiled=[]
    stats=Counter();covered=Counter()
    for q,v in data.items():
        r=lookup.get(q)
        math=structure(r,v['kind']) if r and r['op'] else None
        why=None if math else (r['reason'] if r else '不在本轮题面核查范围')
        s=v['stem']
        if r:
            tag=v['kind']+('有图' if v['image'] else '无图')
            stats[tag]+=1
            if math:covered[tag]+=1
        anchor=hashlib.sha256(s.encode('utf8')).hexdigest()
        image_info=None
        if math and math['conversion'].startswith('读图'):
            im=ROOT/f'data/xes3g5m/official/XES3G5M/metadata/images/question_{q}-image_0.png'
            image_info=dict(name=im.name,sha256=sha(im),source='static_question_image')
        item=dict(question_id=q,version=VER,cluster=grp[q]['cluster'],kind=v['kind'],has_image=v['image'],
           paths=v['paths'],leaves=v['leaves'],math=math,missing_reason=why,
           q_status='reviewed_routes' if math else 'unknown',unknown_codes=None if math else '?'*len(Q),
           evidence=dict(source='XES3G5M static question',path_count=len(v['paths']),stem_sha256=anchor,
               spans=([[a.start(),a.end()] for a in re.finditer(r'\d+',re.sub(r'question_\d+-image_\d+',lambda m:' '*len(m.group()),s))] if math else []),
               scope=[0,len(s)] if r else None,review_count=int(bool(r)),support_i=[],counter_i=[],event_scope='not_applicable',
               visible='static_catalog',image_evidence=image_info,uncertainty='single_image_read' if image_info else (('single_reading_text_sufficient_image_not_required' if v['image'] else 'single_reading') if math else 'unknown')))
        compiled.append(item)
    assert len(set(p for v in compiled for p in v['paths']))==1235
    assert sum(bool(x['math']) for x in compiled)==683
    lines(out/'items.jsonl',compiled)
    lines(out/'samples.jsonl',(dict(q=x['question_id'],cluster=x['cluster'],coded=bool(x['math'])) for x in compiled))
    save(out/'skills.json',dict(version=VER,order=list(Q),names=Q,codes={'1':'本解法采用','0':'本解法不需要','?':'未知'},
         methods={'algebra':'以指定变量列式求解','parts':'按份数、数量差或等距关系算术还原','substitute':'按定义和适用范围直接求量'},
         use='仅描述列出的解法。未核其他解法，不能由整题结果断定步骤掌握。'))
    save(out/'summary.json',dict(total=len(compiled),clusters=len({v['cluster'] for v in compiled}),strata=stats,coded=covered,
        classes=Counter(x['math']['op'] for x in compiled if x['math']),paths=sum(len(v['paths']) for v in compiled),
        q_unknown=sum(not v['math'] for v in compiled),source_sha=sha(bank)))
    print('coverage',dict(covered),dict(stats))
