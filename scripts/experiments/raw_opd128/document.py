"""Prepare the verified four-arm comparison and paired examples for the project reports."""
import hashlib, json, sys
from pathlib import Path
def read(p):return json.loads(p.read_text('utf-8-sig'))
def dump(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=1)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fmt(x):return f'{x:+.4f}'.replace('-','−')
def main(out):
    r=out.parent
    src=r/'pairAREH01'
    m=read(src/'verified.json')
    assert m["arms"]=="SAERH" and m["checks"]==700 and m["attempts"]==568
    assert digest(src/'responses.jsonl')==m['response_file']
    rows=[json.loads(t) for t in (src/'responses.jsonl').read_text('utf8').splitlines()]
    g=m['group']
    for k,a in g.items():
        assert a['eos']==a['graded']==140 and a['no_eos']==a['empty']==0
        assert abs(a['mean'][-1]-sum(v['scores'][-1] for v in rows if v['arm']==k)/140)<1e-9
    assert [(x['i'],x['scores'][-1]) for x in rows if x['i'] in (74,75) and x['arm'] in 'ER']==[(74,5),(75,1.5),(74,1.5),(75,4.25)]
    names={'S':'起点','A':'纯 SFT','E':'正向 KL','R':'反向 KL','H':'按熵混合'}
    comp=[['方法','历史','策略','连贯','易懂','四维均分']]
    for k in 'SAERH':
        x=g[k]['mean']
        comp.append([k+'　'+names[k]]+[f'{v:.4f}' for v in x[:4]+x[-1:]])
    pairs=[['比较','平均差','下界','上界','升 / 平 / 降','人数']]
    for key in ['H-E','R-E','R-A','R-S','H-R']:
        x=m['paired'][key]
        assert x['n']==140 and x['clusters']==92 and x['ci'][0]<0<x['ci'][1]
        pairs.append([key.replace('-',' 减 '),fmt(x['effect'][-1]),*(fmt(t) for t in x['ci']),f"{x['wins']} / {x['ties']} / {x['losses']}",'140'])
    pages=[
    [['heading','1.13 续　原专家稿续训时，反向 KL 均分最高'],
     ['lead','2026 年 12 月 25 日　反向 KL 比纯 SFT 高 0.0732 分，比正向 KL 高 0.1179 分。两项配对差的 95% 区间都包含零。'],
     ['body','Qwen2.5-7B-Instruct（a09a354）配 V4 完整卡和外置诊断。S 为修订稿 SFT420 第一轮（8618589c）。各组从 S 独立续训相同 128 人、57 题，批量 4，32 步，学习率 5×10⁻⁵，种子 42。'],
     ['table',dict(rows=comp,width=[2246,1450,1450,1450,1450,2120],highlight=4)],
     ['body','A 只学原专家正文和结束符。E、R、H 用同一份原稿，交叉熵和在策略蒸馏各占一半。冻结教师额外读取已核验的数学、历史和教学提示。学生自行采样，双方沿相同回复前缀比较下一词分布。'],
     ['body','H 借鉴 Jin 等（ICML 2026）的教师熵阈值。熵高于 0.8 时平均正反两项，其他位置只用反向项。项目保留全词表和等权位置。原论文用采样反向项加前 16 个候选上的正向项。'],
     ['note','开发 140 人、92 题。仅公开输入，单人贪心，上限 384。每组 140 份均自然结束，空答和截断均为 0。北邮 deepseek-v4-flash 依 LongTutor 官方 Content 单项评分。']],
    [['heading','1.13 续　按教师熵混合未显示稳定收益'],
     ['lead','主比较 H 减 E 为 +0.0071 分。59 人提升、24 人持平、57 人下降。下表按当前题整簇重采样两万次，列出均分差及 95% 区间。'],
     ['body','正差表示前一组得分更高。R 减 E 的四个分项均为正，但同一个模型在不同题上可能给出相反的教学效果。'],
     ['table',dict(rows=pairs,width=[1780,1490,1490,1490,2496,1420],highlight=1)],
     ['body','第 75 人，背向行走。R 分别计算两人走过的路程再相加，得 4.25 分。E 把两人的时间加起来再乘一人的速度，得 1.50 分。'],
     ['body','第 74 人，十位看错后总和多 30。E 引导学生数出相差几个十，得 5.00 分。R 把方向看反，还写成 6 − x = 30，得 1.50 分。'],
     ['body','原稿保留了无据描述和代答风险。上述两例只说明可能出现的错误。单种子探索不支持改动固定基准。公开教师 B 尚未完成回传，不能据此估计额外备课的独立贡献。'],
     ['note','运行目录 outputs/pa_opsd/raw_opd128_20261225_r1。逐题回复和区间见 pairAREH01。A、R 的 03 表示重新回传，未重复训练。']]]
    dump(out/'pages.json',pages)
    slides=[]
    def slide(title,sub,footer,first,second,table,note):
        slides.append(dict(title=title,sub=sub,footer=footer,first=first,second=second,table=table,note=note))
    slide('原专家稿续训中，反向 KL 的教学均分最高',
          '各组从修订稿 SFT420 首轮独立续训 128 人、32 步。固定 V4 完整学情卡、外置诊断和教学策略',
          '2026 年 12 月 25 日　LongTutor 开发集 140 人，北邮 deepseek-v4-flash 评分。各组首答上限 384，均自然结束，无空答。',
          '反向 KL 比纯 SFT 高 0.0732 分，配对差的 95% 区间为 −0.1147 至 +0.2483。',
          '原稿含无据描述和代答风险。此次仅替换续训正文，保留首轮起点 2.8946。',
          [['训练方法','历史利用','策略匹配','四维均分','较起点']]+[[x[0],x[1],x[2],x[5],fmt(m['paired'][k+'-S']['effect'][-1])] for k,x in zip('AERH',comp[2:])],
          '起点权重 8618589c，Qwen2.5-7B-Instruct，学习率 5×10⁻⁵，种子 42。蒸馏组用相同备课，正文 CE 与 KL 各半。四维还包括连贯与易懂。')
    slide('按教师熵混合后，教学均分只增加 0.0071',
          '教师熵高于 0.8 时，H 平均正反两个方向的 KL。其余位置只用反向 KL。各位置等权',
          'LongTutor 同一批 140 人。按 92 道当前题整簇重采样 20,000 次。方法参考 Jin 等的 ICML 2026 论文，项目使用全词表。',
          '第 75 人问两家距离。反向组分别算路程再相加，正向组把两人的时间加在一起。',
          '第 74 人问十位看错。正向组引导数几个十，反向组却写成 6 − x = 30。',
          [['前组减后组','均分差','95% 下界','95% 上界','升 / 平 / 降']]+[p[:5] for p in pairs[1:5]],
          'E 正向，R 反向，H 按教师熵混合，A 纯 SFT，S 未续训。四个区间都包含零。B 公开教师待回传，不据此解释备课贡献。')
    dump(out/'slides.json',slides)
    dump(out/'verified.json',dict(source=digest(src/'verified.json'),pages=digest(out/'pages.json'),slides=digest(out/'slides.json')))
if __name__=='__main__':main(Path(sys.argv[1]))
