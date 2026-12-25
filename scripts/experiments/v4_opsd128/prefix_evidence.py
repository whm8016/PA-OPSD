"""Join two independent readings of the original E samples with teacher-only replays."""
from collections import Counter
from pathlib import Path
from statistics import mean
import csv, sys
from .train import dump,read,rows,sha


# Manual, question-specific reading of the E trajectory before any auxiliary
# forward. The old problem was described *in the reply* before emitting 对/错.
# This flag does not measure whether the model had already selected it internally.
NAMED={10,11,12,19,20,22,24,25,27,28,31,32,33,34,40,52,66,74,75,76,80,82,83,84,85,86,87,89,90,92,93,100,101,104,106}
TRAJECTORY="854e7179a100e510383e591dabe2d522b6f3f5c4b4ebf40c167541def440003f"


def prepare(out):
    root=out.parent
    src=root/'trajectoryAudit01/checks.json'
    prep=root/'replayPrep01/panel.jsonl'
    notes=root/'materials03/audit.jsonl'
    assert sha(src)==read(src.parent/'verified.json')['checks']==TRAJECTORY
    assert sha(prep)==read(prep.parent/'verified.json')['panel']
    assert sha(notes)==read(notes.parent/'manifest.json')['audit']
    outrows=[]
    for x,t,m in zip(read(src),rows(prep),rows(notes),strict=True):
        assert x['id']==t['id']==m['id'] and x['i']==t['i']==m['i']
        assert x['position']==t['pos'] and x['n']==t['n'] and x['agree']
        assert (x['position'] is not None)==t['hit']
        a=x['judge1'];b=x['judge2'];i=x['i']
        cls=a['category']
        assert cls==b['category'] and a['loc']==b['loc']
        assert (cls!='N') == (t['hit'] and i!=79)
        named='无明确旧题断言' if cls=='N' else '先提题' if i in NAMED else '先判正误'
        if cls!='N':
            assert x['tag']==t['phrase']
            assert t['prefix'][-1]==x['tag'][0]
            assert (x['tag'][-1]=='对')==(t['target']==32664)
            assert ' '.join(t['original'].split())==x['response']
        info=''
        if a['loc'].isdigit():
            loc=int(a['loc'])
            info=x['history'][loc-1]
            selected=[q for q in m['events'] if q['shown']==loc]
            assert len(selected)<=1 and all(q['event']==info for q in selected)
            note=('仅题意' if selected[0]['topic_only'] else '已标正误') if selected else '未指定此条'
        else:note='无法比较'
        outrows.append(dict(i=i,step=t['step'],label=cls,order=named,teacher_note=note,
            event=info,position=t['pos'],left=t['prefix'] if t['hit'] else '',target=x['tag'],
            quotes=[a['phrase'],b['phrase']],reply=x['response'],ref=m['revised'],id=x['id'],samples=t['samples_sha']))
    assert [x['i'] for x in outrows]==list(range(1,129))
    assert NAMED=={x['i'] for x in outrows if x['order']=='先提题'}
    dump(out/'alignment.json',outrows)
    checks=Counter(x['label'] for x in outrows)
    order=Counter(x['order'] for x in outrows if x['label']=='W')
    referenced=Counter(x['teacher_note'] for x in outrows if x['label']=='W')
    record=dict(source=sha(src),prep=sha(prep),notes=sha(notes),n=len(outrows),labels=checks,
         wrong_order=order,wrong_teacher_note=referenced,data=sha(out/'alignment.json'),code=sha(Path(__file__)),api=0)
    dump(out/'verified.json',record)
    print(checks,order,referenced)


def stats(s):
    assert s and all(x['hit'] for x in s)
    result={'n':len(s)}
    for k in 'BCDE':
        result[k]=dict(p=mean(x[k+'_p_right'] for x in s),neg=mean(x[k+'_p_wrong'] for x in s),
                       right=sum(x[k+'_gap']>0 for x in s),wrong=sum(x[k+'_gap']<0 for x in s),
                       tie=sum(x[k+'_gap']==0 for x in s))
    for k in ['C-B','D-B','E-B','E-C','E-D']:
        vals=[x[k+'_dg_gap'] for x in s]
        result[k]=dict(positive=sum(v < -1e-12 for v in vals),negative=sum(v > 1e-12 for v in vals),
            tie=sum(abs(v)<=1e-12 for v in vals),mean_negative_gradient=-mean(vals),
            delta_positive=mean(x[k[0]+'_p_right']-x[k[2]+'_p_right'] for x in s))
    return result


def check_first_step(root,metrics):
    """B's public snapshot equals the student only before its first update."""
    panel=rows(root/'replayPrep01/panel.jsonl')[:4]
    anchors=[]
    for arm in 'BCDE':
        job=root/(arm+'_short01_gpu')
        trace=job/'result/rollouts.jsonl'
        assert sha(trace)==read(job/'verified.json')['artifacts']['rollouts.jsonl']
        for r,t,y in zip(rows(trace),panel,metrics[:4],strict=True):
            j=t['read_pos']
            assert r['id']==t['id']==y['id'] and r['tokens']==t['tokens']
            assert r['teacher']==t['prompts'][arm] and r['prompt']==t['prompts']['B']
            measured=r['kl_gradient'][j]
            expected=0. if arm=='B' else y[arm+'-B_dg_full_l2']
            allowance=.012*expected + r['kl_floor']/(len(r['tokens'])**.5)
            assert abs(measured-expected)<=allowance,(arm,t['i'],measured,expected,allowance)
            anchors.append(dict(arm=arm,i=t['i'],position=j,hit=t['hit'],measured=measured,
                                expected=expected,tolerance=allowance,trace=sha(trace)))
    assert len(anchors)==16
    return anchors


def report(out,mapping,replay):
    from .risks import timestamp
    root=out.parent
    path=root/mapping/'alignment.json';src=root/replay/'events.jsonl'
    assert sha(path)==read(path.parent/'verified.json')['data']
    cfg=read(src.parent/'verified.json')
    assert cfg['readouts']==512 and cfg['kl_positions']==18031 and cfg['n']==128
    assert sha(src)==cfg['files'][src.name]
    data=[]
    panel=root/'materials03/fit.jsonl'
    assert sha(panel)==read(panel.parent/'manifest.json')['fit']
    for x,y,v in zip(read(path),rows(src),rows(panel),strict=True):
        assert x['id']==y['id'] and x['position']==y['pos'] and x['i']==y['i']
        assert x['id']==v['id']
        x['seconds_prior']=None
        if x['event']:
            x['seconds_prior']=(timestamp(v['public'][1]['content'])-timestamp(x['event'])).total_seconds()
            assert x['seconds_prior']>=0
        assert x['samples']==y['samples_sha'] and x['step']==y['step']
        assert y['hit']==(x['position'] is not None)
        data.append(dict(x,**{k:v for k,v in y.items() if k not in x}))
    assert len(data)==128
    anchors=check_first_step(root,data)
    dump(out/'first_step_all.json',anchors)
    groups={'可读出对错的词元':[x for x in data if x['hit']],
            '明确提旧题正误':[x for x in data if x['label']!='N'],
            '说对且记录正确':[x for x in data if x['label']=='T'],
            '说错且记录错误':[x for x in data if x['label']=='F'],
            '断言但所指待核':[x for x in data if x['label']=='U'],
            '错题说成答对':[x for x in data if x['label']=='W']}
    group=groups['错题说成答对']
    for k in ('先提题','先判正误'):
        groups['其中'+k]=[x for x in group if x['order']==k]
    for k in ('已标正误','未指定此条'):
        groups['其中备课'+k]=[x for x in group if x['teacher_note']==k]
    groups['其中严格早于当前题']=[x for x in group if x['seconds_prior']>0]
    assert [x['i'] for x in group if not x['seconds_prior']]==[63,93]
    summary={key:stats(s) for key,s in groups.items() if s}
    with (out/'训练原句与教师读出.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['训练行','步','判断','语序','备课与引用','对应历史','间隔秒','目标位置从0起','原前缀','核对词',
                    *[k+'给“'+n+'”的概率' for k in 'BCDE' for n in '对错'],
                    'E与B的直接负梯度差（对减错）','学生原文','CE示范'])
        for x in data:
            values=[x[k+'_p_'+t] for k in 'BCDE' for t in ('right','wrong')]+[-x['E-B_dg_gap']] if x['hit'] else ['']*9
            w.writerow([*[x[k] for k in ('i','step','label','order','teacher_note','event','seconds_prior','position','left','target')],
                        *values,x['reply'],x['ref']])
    def show(x):
        return f"{x['p']:.3f} / {x['neg']:.3f}"
    md=['# 在训练时的真实前缀上重放冻结教师','',
        '使用 E 组 128 人训练轨迹，按原始采样词元找第一次“做、答、算”紧接单个“对”或“错”的位置。79 人命中，另 49 人仅核首词。四种教师各回放 128 人，合计 512 次零更新前向。实测每个前缀只读一个位置，原训练共 18,031 个 KL 位置。','',
        '两次匿名审阅独立核对 128 人。79 人中有 1 人说的是当前题，只作词元分析。余下 78 人中有 5 人无法明确定位，73 人能定位。13 份错题说成答对，其中 6 份在写出“对”前已描述旧题，7 份在其后才描述。语序只按真实回复中出现的文字判断。','',
        '|条件|人数|B 对 / 错|C 对 / 错|D 对 / 错|E 对 / 错|E 较 B 更偏向对 / 持平 / 更偏向错|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for key,s in summary.items():
        g=s['E-B']
        md.append('|'+'|'.join([key,str(s['n']),*[show(s[k]) for k in 'BCDE'],
                   f"{g['positive']} / {g['tie']} / {g['negative']}"])+'|')
    md+=['','各教师列为全词表中两个字的平均概率，其他词也占概率质量。最后一列计算 E 相对 B 的负梯度变化，只比较“对”减“错”这一项，绝对值不超过 10⁻¹² 记为持平。语序和备课是否提到同一条记录是两种划分，不能相加。','',
         '训练第 63、93 人引用的是同秒但原序靠前的记录，两条均未由备课指定。另 11 条严格早于当前题。','',
         '同一学生参数、同一回复前缀下，正向 KL 对学生输出分数的梯度为 (学生分布 − 教师分布) × 0.5 / (4 × 回复长度)。替换教师后，做差可消去学生项。核验保留全词表，第一步另外对照实测梯度范数。首批 4 人中只有第 4 人命中“对”或“错”，前 3 人仅核验首词。','',
         '这里用原训练中的 E 轨迹作条件。教师变动后的实际学生轨迹、交叉熵梯度、参数更新和新题效果均不能由这项差值推算。概率均值没有按句长加权，梯度方向逐人保留了原长度。','',
         f'[逐人原句、旧题正误、示范和概率](训练原句与教师读出.csv) · [四组首步梯度复核](first_step_all.json) · [512 次前向验收](../{replay}/verified.json) · [引文与先后顺序](../{mapping}/alignment.json)']
    (out/'README.md').write_text('\n'.join(md)+'\n','utf8')
    dump(out/'verified.json',dict(n=len(data),summary=summary,source=sha(src),mapping=sha(path),anchors=sha(out/'first_step_all.json'),
        table=sha(out/'训练原句与教师读出.csv'),md=sha(out/'README.md'),code=sha(Path(__file__)),api=0))
    print(summary['错题说成答对'])


if __name__=='__main__':
    {'prepare':prepare,'report':report}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
