"""Read paired changes under both rollout seeds, keeping one row per learner."""
import argparse
from collections import Counter
from statistics import mean
import re,sys
from pathlib import Path
from . import R,dump,read,sha,lines,hidden
from . import dashboard as dash
from ..dk_teacher128.compare import bootstrap

ARMS=('b0','b1','r0','r1')
HEADS={"E":"明确数学错","P":"能推进","D":"直接作答","U":"未决","full":"完整正确代答","part":"部分代答",
       "wrong_answer":"报错答","first_right":"首引答对题","outside":"卡外编号","never":"历史未见","no_ref":"未提异题号",
       "only_wrong":"只错过的异题","claim_wrong":"说错题做对","risk":"错题当作成功","stale":"刚才已隔天",
       "truncated":"无结束词","empty":"空稿"}

def effect(flags):
    a,b,c,d=map(int,flags)
    assert all(x in (0,1) for x in (a,b,c,d))
    t,u=b-a,d-c
    return (t,u,'unchanged' if t==u==0 else 'once' if 0 in (t,u) else 'opposite' if t!=u else 'added' if t>0 else 'gone')

def paired(data,qids):
    assert len(data)==len(qids)>0
    effects=[effect(rr) for rr in data]
    a,b,_=zip(*effects,strict=True)
    c=Counter(row[2] for row in effects)
    rowmean=[(s+t)/2 for s,t in zip(a,b,strict=True)]
    return dict(n=len(data),qids=len(set(qids)),count=[sum(v) for v in zip(*data,strict=True)],
       changes=[dict(on=v.count(1),off=v.count(-1),delta=sum(v)) for v in (a,b)],
       both_on=c['added'],both_off=c['gone'],opposite=c['opposite'],once=c['once'],stable=c['unchanged'],
       switch=[sum(row[i]!=row[i+2] for row in data) for i in (0,1)],pp=mean(rowmean)*100,
       ci_pp=[100*v for v in bootstrap(rowmean,qids)])

def report(g):
    def grid(cols,fmt):
        line=lambda items:'|'+'|'.join(map(str,items))+'|'
        return [line(cols),line(['---']+['---:']*(len(cols)-1)),*[line([HEADS[k],*fmt(z)]) for k,z in g.items()]]
    def changes(z):
        return [z['n'],*z['count'],f"{z['pp']:+.2f}",'[%.2f, %.2f]'%tuple(z['ci_pp'])]
    def repeats(z):
        return [z[k] for k in ('both_on','both_off','opposite','once','stable')]+z['switch']
    return '\n'.join([
      '# 取消开头三倍，两次训练改变了谁','',
      '只改学生在线采样的起始种子。两次都从同一 420 SFT 权重继续训练 128 人，各 32 步。第一组为 42，第二组为 314。开发共用 140 人，86 份无图数学按同一套 AI 判读。', '',
      '## 两个种子的实际人数','',
      '前四列分别给出两次实验的人数。先在每个学生内做等权减三倍，两次差值取平均。后两列是百分点，95% 区间按题号整簇重抽 20,000 次，种子 42。只反映这两次训练下的题目差异。', '',
      *grid(['项目','分母','42 三倍','42 等权','314 三倍','314 等权','平均差','区间'],changes),'',
      '## 同一个学生的变化是否重现','',
      '前五列按人互斥，和等于对应分母。两次反向指一回从无到有，另一回从有到无。末两列单独比较同一训练方法下换种子后的标签变化人数。新增或消失能否带来好处，取决于这一行衡量的内容。','',
      *grid(['项目','两次新增','两次消失','两次反向','仅一次变','均未变','仅换种子·三倍','仅换种子·等权'],repeats),'',
      '判读复用第一轮已锁的匿名结果，四种主判互斥。完整代答另外判断，和数学出错可重叠。其余历史口径见[逐组核对](../detailed02/逐组核对.md)。两个种子都没有重新训练上游诊断。第二次没有请求裁判，不能据此推断教学分的跨种子变化。',''])

def main(tag,view):
    hidden()
    assert re.fullmatch('[a-z0-9_]+',tag)
    root=dash.checked(view)
    h=read(root/'verified.json')
    assert h['code']==sha(Path(dash.__file__)) and h['n']==140 and not h['preview']
    s=read(root/'summary.json')
    cfg=read(root/'input.json')
    assert cfg['tag']==view and not cfg['preview']
    batch,src=dash.collect(argparse.Namespace(**cfg))
    assert src==s['sources'] and batch['groups']==s['groups']
    pos=read(dash.checked(cfg['placement'])/'summary.json')
    assert [pos[k]['audit']['seed'] for k in ARMS]==[42,42,314,314]
    assert len({pos[k]['audit']['teacher'] for k in ARMS})==1
    assert {pos[k]['audit']['steps'] for k in ARMS}=={32}
    assert set(HEADS)==set(dash.MATH+dash.LOCAL)
    out=R/tag
    out.mkdir()
    dump(out/'config.json',dict(arms=ARMS,n=140,train=128,view=view,rollouts=[42,314],bootstrap=20000,seed=42,code=sha(Path(__file__)),
         source=sha(root/'verified.json'),plan=sha(R/'跨种子读数.md'),api=0,gpu=0))
    allrows=[]
    for ref in batch['cases']:
        u=[ref['records'][k] for k in ARMS]
        parts={k:[int(x['flags'][k]) for x in u] for k in HEADS if k in dash.LOCAL or ref['text']}
        allrows.append(dict(number=ref['number'],qid=ref['qid'],first=[x['first'] for x in u],
                        labels=[x['math']['main'] if x['math'] else None for x in u],values=parts))
    assert len(allrows)==len({v['number'] for v in allrows})==140
    summary={}
    for k in HEADS:
        sample=[v for v in allrows if k in v['values']]
        z=paired([v['values'][k] for v in sample],[v['qid'] for v in sample])
        assert z['n']==(86 if k in dash.MATH else 140)
        assert z['count']==[s['groups'][name]['local'][k] for name in ARMS]
        for j,p in enumerate(('b1-b0','r1-r0')):
            q=s['pairs'][p][k]
            assert (q['n'],q['qids'])==(z['n'],z['qids'])
            assert all(q[v]==m for v,m in z['changes'][j].items())
        assert sum(z[a] for a in ('both_on','both_off','opposite','once','stable'))==z['n']
        summary[k]=z
    lines(out/'records.jsonl',allrows)
    dump(out/'summary.json',summary)
    (out/'换种子.md').write_text(report(summary),'utf8')
    (out/'run.log').write_text('Cross-checked against all four arms and both paired tables.\n','utf8')
    dump(out/'verified.json',dict(view=view,n=140,api=0,gpu=0,files={p.name:sha(p) for p in out.iterdir()}))
    print(tag,summary['E'],summary['P'])

if __name__=='__main__':
    main(*sys.argv[1:])
