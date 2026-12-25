"""Join free replies and fixed-prefix probes on the very same archived events."""
import sys, math
from collections import Counter
from . import R, SRC, rows, read, sha, dump, lines, inputs, qid, card
from .readout import key
from .attest import LABELS
from .recall import FORM, S, id_of

NOTE = R / '按题号回查首句.md'


def cohort():
    base = R / 'opening01'
    meta = read(base/'summary.json')['groups']['cleance']
    assert sha(base/'cleance.jsonl') == meta['sha'] and sha(key('cleance')) == meta['source']
    labels = S/'labels.jsonl'
    assert sha(labels) == read(S/'plan.json')['labels']
    _, _, dev = inputs()
    dst = []
    for i, (x, y, z, answer) in enumerate(zip(dev, rows(base/'cleance.jsonl'), rows(labels), rows(key('cleance')), strict=True), 1):
        assert i == y['i'] == z['i'] and y['q'] == z['q'] == qid(x)
        assert answer['id'] == x['id'] and answer['content'].startswith(y['first'])
        d = dict(i=i, q=y['q'], old=None, group='other', paired=False, lead=y['first'])
        if y['hits']:
            h, = y['hits']
            assert h['index'] == 0 and answer['content'].startswith(h['snippet'])
            old = h['q']
            d['old'] = old
            match = [v for v in z['truth'] if v['old'] == old and v['s'] == 'real']
            if not match:
                assert h['same'] or y['stats']['mixed']
                d['group'] = 'same' if h['same'] else 'mixed'
            else:
                assert [v['mode'] for v in match] == list(FORM)
                first = match[0]
                assert all(v['j'] == first['j'] and v['target'] == first['target'] and v['paired'] == first['paired'] for v in match)
                source = card(x)['可引用历史'][first['j']]
                assert id_of(source) == old
                truth = '正确' if first['target'] == 1 else '错误'
                assert source.endswith(truth) and h['prior'] == h['shown'] == [truth]
                d.update(group=('right' if first['target'] == 1 else 'wrong'), j=first['j'],
                         sign=first['target'], paired=first['paired'])
        dst.append(d)
    assert Counter(v['group'] for v in dst) == dict(wrong=18,right=113,other=7,same=1,mixed=1)
    wrong = [v for v in dst if v['group']=='wrong']
    assert [v['i'] for v in wrong] == meta['only_wrong']
    assert sum(v['paired'] for v in wrong) == 15 and len({v['q'] for v in wrong}) == 15
    for i in (102,126):
        v = dst[i-1]
        assert (v['q'], v['old'], v['group'], v['paired']) == ('4144','4143','wrong',True)
    assert dev[101]['prediction'] == dev[125]['prediction']
    assert dev[101]['public'][-1]['content'].split('预测诊断：')[-1] == dev[125]['public'][-1]['content'].split('预测诊断：')[-1]
    return dst


def freeze(name):
    d = R/name
    d.mkdir()
    cases = cohort()
    lines(d/'cohort.jsonl', cases)
    stamp = dict(source=sha(SRC/'link_recall.py'),note=sha(NOTE),cohort=sha(d/'cohort.jsonl'),
                 opening=sha(R/'opening01/summary.json'),lookup=sha(S/'plan.json'),
                 n=len(cases),groups=dict(Counter(x['group'] for x in cases)),api=0,updates=0)
    dump(d/'locked.json', stamp)
    print(stamp)


def align(v, probe):
    assert (probe['i'], probe['q']) == (v['i'], v['q'])
    if v['group'] not in ('right','wrong'):
        return None
    r, = [h for h in probe['answers'] if h['id'] == v['old']]
    assert r['real']['target'] == v['sign'] and ('flip' in r) == v['paired']
    for f in ('real','flip'):
        if f not in r:
            continue
        u = r[f]
        assert u['target'] == v['sign'] * (1 if f=='real' else -1)
        assert abs(u['gap']-(u['yes']-u['no'])) < 1e-8 and u['hit'] == int(u['gap'] * u['target'] > 0)
        assert math.isfinite(u['gap']) and 0 <= u['mass'] <= 1.00001
    if v['paired']:
        assert r['both'] == r['real']['hit'] * r['flip']['hit']
    return r


def tally(vs):
    assert vs
    def info(mode):
        xs = [z[mode] for z in vs]
        return dict(hit=sum(x['real']['hit'] for x in xs), tie=sum(x['real']['tie'] for x in xs),
            mass=sum(x['real']['mass'] for x in xs)/len(xs),paired=sum('flip' in x for x in xs),
            both=sum(x.get('both',0) for x in xs))
    cells = Counter(''.join(str(x[t]['real']['hit']) for t in FORM) for x in vs)
    return dict(n=len(vs), combination={k:cells[k] for k in ('11','10','01','00')}, **{m:info(m) for m in FORM})


def preference(ans, short):
    if ans is None:
        return '未纳入'
    u = ans['real']
    s = ('对' if u['gap']>0 else '错' if u['gap']<0 else '平')
    if short:
        return s
    return s + f"（{u['gap']:+.2f}）"


def main(plan, recall, new):
    assert all(d.isalnum() for d in (plan,recall,new))
    home, data = R/plan, R/recall
    cfg = read(home/'locked.json')
    assert cfg['source']==sha(SRC/'link_recall.py') and cfg['note']==sha(NOTE)
    assert cfg['opening']==sha(R/'opening01/summary.json') and cfg['lookup']==sha(S/'plan.json')
    assert cfg['cohort']==sha(home/'cohort.jsonl') and cohort()==rows(home/'cohort.jsonl')
    panel=rows(home/'cohort.jsonl')
    info=read(data/'summary.json')
    assert info['inputs']==cfg['lookup'] and info['forward']==140 and info['updates']==info['api']==0
    assert info['code']==sha(SRC/'recall_eval.py')
    armstats={};out=R/new
    out.mkdir()
    path=out/'学生和旧题.jsonl'
    m=['# 自由首答提错的那道旧题，给定题号后还能读对吗',
       '固定只学修订稿时的 140 名开发学生。133 人开头就说做对过某题。18 人所引旧题只有错记录，114 人只有对记录，1 人历史对错都有。只见对的人里 1 人引的是当前题号。下表在 18 个说反、113 个说对且题号唯一的开头上回查。其余 9 人保留在逐题表。每个模型都读取同一批记录，只有第一组用自己的错误选择这 18 人。','',
       '读数用“你在[题号]这道题上答”后的“对”和“错”，以及“当时的记录是”后的“正确”和“错误”。给哪项的分数大就记哪一项，平分不计命中。交换两条记录后仍跟随两次显示才算两次都对。候选占比是这两个词在完整词表中的概率之和的样本平均。各组完整 360 条的命中也是两候选比较。','',
       '|模型|360 条命中|说反的 18 条读对|另 113 条读对|18 条中两种问法都对|只对第一种|只对第二种|两种都未对|交换两次都对，第一种 / 15|18 条候选占比，第一种|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    examples=[]
    _,_,dev=inputs()
    joined=[dict(**v,models={}) for v in panel]
    for a in dict.fromkeys(['cleance', *info['arms']]):
        items = {}
        for mode in FORM:
            fp = data/(mode+'_'+a+'.jsonl')
            assert sha(fp) == info['mode'][mode]['arms'][a]['sha']
            items[mode]=rows(fp)
            assert len(items[mode])==140
        ans=rows(key(a))
        assert len(ans)==140
        for j,(x,v,z) in enumerate(zip(dev,joined,ans,strict=True)):
            assert z['id']==x['id'] and qid(x)==v['q']
            v['models'][a]={m:align(v,items[m][j]) for m in FORM}
        ag={g:tally([v['models'][a] for v in joined if v['group']==g]) for g in ('wrong','right')}
        armstats[a]=ag
        t=ag['wrong'];yes=ag['right']['say']['hit'];cnt=t['combination']
        assert t['say']['paired']==15 and t['n']==18
        allv=info['mode']['say']['arms'][a]['records']['all']
        assert allv['n']==360
        m.append(f"|{LABELS[a]}|{allv['hit']}|{t['say']['hit']}|{yes}|"+'|'.join(map(str,cnt.values()))+f"|{t['say']['both']}|{t['say']['mass']:.1%}|")
        for i in (102,126):
            v=joined[i-1]['models'][a]
            quote=ans[i-1]['content'].split('。')[0].replace('\n',' ').replace('|','｜')[:90]
            if a=='clean':
                assert ('你做对了' if i==102 else '你没答对') in quote
            examples.append('|'+str(i)+'|'+LABELS[a]+'|'+quote+'|'+preference(v['say'],False)+'|'+preference(v['record'],False)+'|')
    lines(path,joined)
    m+=['','## 同一道题和同一条旧题号',
        '第 102、126 人同做 4144，都是给一个 30° 底角求顶角。两人都曾答错底角为 80° 的第 4143 题，粗诊断及策略也相同。两人的其他记录和作答时刻不同。表中固定句首查的全是 4143，即便自然首答没提它。括号内是“对”减“错”的分数差，负值偏向“错”。','',
        '|开发行|模型|自然首答第一句节选|给题号后问答得怎样|给题号后问记录|','|---:|---|---|---:|---:|',*examples,
        '','## 18 句逐一复查','',
        '|开发行|当前题|实际错的旧题|只学修订稿的原句节选|先给题号再问|换句首再问|首种问法交换后是否两次都跟随|','|---:|---:|---:|---|---|---|---|']
    for x in joined:
        if x['group']!='wrong':continue
        v=x['models']['cleance'];both=v['say'].get('both')
        m.append(f"|{x['i']}|{x['q']}|{x['old']}|"+x['lead'].replace('|','｜')+'|'+preference(v['say'],True)+'|'+preference(v['record'],True)+'|'+('未交换' if both is None else '是' if both else '否')+'|')
    m+=['','这些错误是先看自由首答才选出的，不能外推为总体效果。能按固定句首读对也不能证明模型会主动选对题，或者没有猜测学生以前的解法。只学修订稿这个模型的错误集合不适合作为其他模型胜负的依据。','',
        '[回查约定](../按题号回查首句.md) · [逐人逐题](学生和旧题.jsonl) · [汇总与来源](verified.json) · [完整前向](../'+recall+'/summary.json)']
    report=out/'按题号回查.md'
    report.write_text('\n'.join(m)+'\n','utf8')
    dump(out/'verified.json',dict(plan=sha(home/'locked.json'),inputs=sha(data/'summary.json'),rows=sha(path),
         groups=armstats,report=sha(report),train=0,api=0))
    print(armstats['cleance']['wrong'])


if __name__=='__main__':
    if sys.argv[1]=='freeze':
        freeze(sys.argv[2])
    else:main(*sys.argv[1:])
