"""Local, ID-checked transcript joins and paired cluster estimates."""
import sys,math
from collections import Counter
from . import R,DK,PRIOR,P,sha,read,rows,dump,lines,hidden,fit_job
from ..tutor_loss20.report import matrix,describe,contrast
from ..tutor_loss20.grade import CFG,engine
from ..dk_teacher128 import qid,header,card
from .refs import expand

LABEL=dict(b1='等权原示范 OPSD',demo='只学 DK 示范',jointdk='DK 示范 + OPSD',optional='撤去必选旧题指令',sdpo='当稿反馈',
           critic='批评后重写',rewrite_control='通用提醒重写',oec='专家接写',first='只学首错纠正',full='学完整纠正后缀',
           scope='双路径按概率加权',uniform='双路径组内等权',generic='通用提醒',lesson='经验提醒')
MAIN=[('jointdk','demo'),('jointdk','b1'),('optional','jointdk'),('sdpo','b1'),('critic','rewrite_control'),('critic','sdpo'),
      ('oec','demo'),('first','demo'),('full','first'),('full','demo'),('scope','uniform'),('lesson','generic')]
def locked(d,suffix=''):
    k=read(d/('lock'+suffix+'.json'))
    f=d/('marks'+suffix+'.jsonl')
    assert k['marks']==sha(f) and k['blind']==sha(d/'blind.jsonl')
    x=rows(f)
    assert sorted(z['n'] for z in x)==list(range(1,len(rows(d/'blind.jsonl'))+1))
    return {z['n']:z for z in x}
def history(tag):
    d=R/('history'+tag)
    key=read(d/'key.json')
    assert key['blind']==sha(d/'blind.jsonl') and sorted(key['order'])==list(range(140))
    a,b=locked(d),locked(d,'02')
    fields=('history','flipped','unsupported','conflict')
    def comp(col):
        assert all(type(z[col])==bool for z in list(a.values())+list(b.values()))
        v=[key['order'][j-1] for j in a if a[j][col] and b[j][col]]
        return dict(first=sum(z[col] for z in a.values()),second=sum(z[col] for z in b.values()),both=len(v),people=sorted(v),agree=sum(a[j][col]==b[j][col] for j in a))
    return key['arm'],{k:comp(k) for k in fields}
def math_marks(d,dev):
    v=read(d/'verified.json')
    assert all(sha(d/f)==h for f,h in v['files'].items())
    marks=locked(d)
    blind=rows(d/'blind.jsonl')
    by={k:rows(d/(k+'.jsonl')) for k in v['arms']}
    pos={k:{} for k in by}
    for m,x in zip(rows(d/'key.jsonl'),blind,strict=True):
        assert m['n']==x['n']
        z=marks[m['n']]
        j=m['i']
        assert z['main'] in ('P','U','E','D') and type(z['full'])==bool
        assert (z['kind']=='none')==(z['main']!='E')
        assert z['kind'] in ('none','relation','arithmetic','condition','other')
        for k in m['arms']:
            assert j not in pos[k] and by[k][j]['text']==x['reply'] and dev[j]['id']==by[k][j]['id']
            pos[k][j]=z
    assert all(sorted(x)==[i for i,a in enumerate(dev) if 'image_' not in header(a)] for x in pos.values())
    return pos
def create(dest):
    dev=rows(P/'dev.jsonl')
    ids=list(map(qid,dev))
    assert len(ids)==140 and len(set(ids))==92
    grades={'b1':rows(PRIOR/'grades01/b1.jsonl')}
    usage={}
    for f in sorted(R.glob('eval[0-9][0-9]/verified.json')):
        v=read(f)
        assert v['config']==CFG
        for k,record in v['results'].items():
            p=f.parent/(k+'.jsonl')
            assert sha(p)==record['sha'] and record['n']==140 and k not in grades
            grades[k]=rows(p)
        usage[f.parent.name]=v
    arts={};metrics={};math_by={};review={};sources={};history_by={}
    for f in sorted(R.glob('math[0-9][0-9]/verified.json')):
        v=read(f)
        for k in v['arms']:
            assert k not in sources
            sources[k]=f.parent.name
        if (f.parent/'lock.json').exists():
            math_by.update(math_marks(f.parent,dev))
    for f in sorted(R.glob('history[0-9][0-9]/lock02.json')):
        if (f.parent/'lock.json').exists():
            k,t=history(f.parent.name[-2:])
            history_by[k]=t
    for k in sorted(set(grades)|set(sources)):
        d=PRIOR/'b1_fit01' if k=='b1' else fit_job(k)
        verified=read(d/'verified.json')
        assert verified['sha']==sha(d/'result/responses.jsonl') and verified['n']==140
        if k in grades:
            q=grades[k]
            assert [x['id'] for x in q]==[x['id'] for x in dev]
            arts[k]=matrix(q)
            metrics[k]=describe(arts[k])
        if k in sources:
            src=R/sources[k]
            z=read(src/'verified.json')
            assert z['sources'][k]==verified['sha']
            review[k]=dict(flags=z['stats'][k],extra=verified.get('extra',{}),adapter=verified['student'],
                           step_change=verified['min_change'] if k!='b1' else min(x['student_change'] for x in rows(d/'result/supervision.jsonl')))
            refs=expand(dev,rows(src/(k+'.jsonl')))
            review[k]['refs']=refs
            review[k]['extended']={tag:sum(bool(x[tag]) for x in refs) for tag in ('explicit','external','missing')}
            if k in math_by:
                mm=math_by[k]
                review[k].update(math=dict(Counter(x['main'] for x in mm.values())),
                    kinds=dict(Counter(x['kind'] for x in mm.values())),answered=sum(x['full'] for x in mm.values()))
    pairs={a+'-'+b:contrast(arts[a],arts[b],ids) for a,b in MAIN if a in arts and b in arts}
    dest.mkdir()
    out=dict(arms=metrics,pairs=pairs,sources=sources,status=review,usage=usage,history=history_by)
    dump(dest/'summary.json',out)
    doc=['# 同起点首答对照','',
         '固定 420 人 SFT 起点，探索训练每组 128 人、32 步，开发 140 人。每次只给学生公开输入和固定预测诊断与策略。教学分按 LongTutor Content 四维等权，满分 5 分，综合分另列。仅评第一次教学正文。','',
         '|训练方法|有效 / 140|四维均分|历史|策略|连贯|易懂|综合|',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in LABEL:
        if k not in metrics:continue
        info=metrics[k]
        vals='|'.join(f'{s:.3f}' if s is not None else '缺' for s in info['mean'].values())
        doc.append(f"|{LABEL[k]}|{info['valid']}|{vals}|")
    doc+=['','## 同一人、同一道题的变化','',
      '|前组减后组|四维差|按 92 题重抽的 95% 区间|升 / 平 / 降|全 140 人缺失值界限|',
      '|---|---:|---:|---:|---:|']
    fmt=lambda v:('至'.join(f'{n:+.3f}' for n in v) if v else '缺失，暂不估计')
    for key,p in pairs.items():
        a,b=key.split('-');v=p['mean4']
        doc.append(f"|{LABEL[a]} 减 {LABEL[b]}|{v['mean']:+.3f}|{fmt(v['ci'])}|{v['win']} / {v['tie']} / {v['loss']}|{fmt(v['all_bounds'])}|")
    doc+=['','区间基于同题整簇 20,000 次有放回重抽，种子 42。有缺失时列出按 1 至 5 分补齐的极端范围，不用手写分数。区间包含零不判定稳定提高。开发集反复使用，单种子、多组探索不能代替未见评测。','',
        '## 历史与数学分开看','',
        '|组别|显式旧题号 /140|卡外 /140|完整历史未见 /140|明确数学错 /86|关系 / 条件 / 算术 / 其他|能推进 /86|完整代答 /86|未决 /86|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in LABEL:
        if k not in review:continue
        z=review[k];v=z['flags'];m=z.get('math',{})
        n=' / '.join(str(z['kinds'].get(t,0)) for t in ('relation','condition','arithmetic','other')) if m else '待核'
        c=lambda k:m.get(k,0) if m else '待核'
        ref=z['extended']
        doc.append(f"|{LABEL[k]}|{ref['explicit']}|{ref['external']}|{ref['missing']}|{c('E')}|{n}|{c('P')}|{z.get('answered','待核')}|{c('U')}|")
    doc+=['','显式编号包括方括号、编号或题号后接数字、第 N 题和 N 号题等模式，后两种要求至少三位数，排除本题。只查方括号会漏掉纯示范组的三人。计数表示本规则抓到的下限。B1 的数学原判 38 错，本表同新稿标准独立复读 42 错，两个口径均保留。']
    doc+=['','对 86 人纯文字题隐藏方法名再由 AI 逐条核查，54 题仅有图片占位，仍计入完整教学分。完整代答与明确错误可重叠。题号列按原稿直接检查，无法发现无号陈述中的错误。','']
    for k,z in history_by.items():
        doc+=['### '+LABEL[k]+' 的学情说法','', '|全 140 人，列间可重叠|初读|复读|两次都标出|同判|','|---|---:|---:|---:|---:|']
        for t,label in zip(('history','flipped','unsupported','conflict'),('回顾历史','明确说反正误','无据断言解题过程或错因','可定位但说错旧题内容')):
            v=z[t];doc.append(f"|{label}|{v['first']}|{v['second']}|{v['both']}|{v['agree']}|")
        doc+=['','两次读稿均由 AI 会话完成。按同一学生标记交集，不能当成人工金标。','']
    (dest/'配对结果.md').write_text('\n'.join(doc)+'\n','utf8')
    dump(dest/'verified.json',dict(arms=list(metrics),diagnostic_only=sorted(set(sources)-set(metrics)),files={p.name:sha(p) for p in dest.iterdir()}))
    print(list(metrics),[(k,round(v['mean4']['mean'],3)) for k,v in pairs.items()])
if __name__=='__main__':
    hidden()
    create(R/sys.argv[1])
