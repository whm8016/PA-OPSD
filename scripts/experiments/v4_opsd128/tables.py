"""Make review tables from verified measurements only, without scoring or inference."""
import sys,json
from pathlib import Path
from .analyze import read,sha,NAMES
def tsv(lines):
    return '\n'.join('|'+'|'.join(str(x) for x in row)+'|' for row in lines)
def diff(n):return f'{n:+.4f}'.replace('-','−')
def ci(x):return '['+', '.join(diff(v) for v in x)+']'
def report(r,q=None):
    arms=r['arms']
    lines=[['组别','有效数','历史利用','策略匹配','连贯','易懂','独立总评','Content','相对起点','平均词元','自然结束','空答','截断'],
           ['---']+['---:']*12]
    for k in arms:
        x=r['group'][k]
        assert x['graded']==140
        lines.append([f'{k} {NAMES[k]}',str(x['graded'])+'/140',*[f'{v:.4f}' for v in x['mean']],
                      '—' if k=='S' else diff(r['paired'][k+'-S']['effect'][-1]),f"{x['length']:.1f}",x['eos'],x['empty'],x['no_eos']])
    tables={'content':tsv(lines)}
    lines=[['组别差值','均分差','95% 区间','胜 / 平 / 负','历史','策略','连贯','易懂'],['---']+['---:']*7]
    for key in ['E-A','E-B','E-S','A-S','B-S','C-S','D-S','C-B','D-B','E-C','E-D','B-A','C-A','D-A','D-C']:
        if key not in r['paired']:continue
        p=r['paired'][key]
        assert p['n']==p['wins']+p['ties']+p['losses']==140
        lines.append([key.replace('-',' − '),diff(p['effect'][-1]),ci(p['ci']),f"{p['wins']} / {p['ties']} / {p['losses']}",*[diff(x) for x in p['effect'][:4]]])
    tables['paired']=tsv(lines)
    lines=[['续训','优化步','正文与 EOS','KL 位置','首步后 KL 均值','最小梯度范数','训练采样未结束','适配器 SHA-256 前缀','训练和生成分钟'],['---']+['---:']*8]
    for k,v in r['training'].items():
        lines.append([k,v['steps'],v['ce_tokens'],v['kl_tokens'],'—' if k=='A' else f"{v['later_kl']:.5f}",f"{v['min_gradient']:.4f}",v['train_truncated'],v['adapter'][:10],f"{v['seconds']/60:.1f}"])
    tables['training']=tsv(lines)
    if q:
        assert q['arms']==arms
        lines=[['组别','历史有据','历史无据或矛盾','历史待核','未引用','数学问题','数学待核','代答候选','数学或历史任一问题','高分中有问题'],['---']+['---:']*9]
        for k,z in q['counts'].items():
            v=z['all']
            assert v['references']+v['no_history']==v['n']==140
            high=z['high']
            lines.append([k,*[v[n] for n in ('supported','unsupported','ambiguous','no_history','math_error','math_unclear','direct','either')],str(high['either'])+'/'+str(high['n'])])
        tables['quality']=tsv(lines)
    return tables

def main(out,name,*quality):
    root=out.parent
    load=lambda f:read(root/f/'verified.json')
    r=load(name);q=load(quality[0]) if quality else None
    tables=report(r,q)
    md=['# LongTutor 固定 V4 的开发集配对结果','表内为已核验的完整组。S 为清洗版 SFT420 第一轮，后续各组从 S 独立训练相同 128 人、32 步。开发集固定 140 人、92 道当前题，撤掉教师后单人贪心生成，上限 384 词元。',
        '## 教学首答',tables['content'],'Content 为前四项等权平均，独立总评不计入。小数先按逐人原始分计算后显示。',
        '## 同人比较',tables['paired'],'按当前题打包重抽 20,000 次，种子 42。胜、平、负按人统计。开发集已多次使用，未校正多重比较。',
        '## 实际训练',tables['training'],'B 至 E 的学生用相同示范和等权位置正向 KL，各占损失一半。A 只用示范。首步后 KL 均值按第 5 至 128 人计算。该时长含单人生成，不含本地校验、传输与评分。']
    if q:
        md.extend(['## 逐人匿名核验',tables['quality'],'每组 140 份。高分为 Content 至少 4 分。模型核查按同一[约定](../../../../scripts/experiments/v4_opsd128/核验约定.md)进行，待核与已发现问题分列，代答可与其他项目重合。S 在本轮重新审阅，历史无据或矛盾从原先 18 人变为 20 人，数学问题从 55 人变为 68 人，首答原文未变。该标记和 IC 单独统计。'])
    md.extend(['## 复核材料',f'[原始回复和逐人评分](../{name}/配对首答.csv) · [配对回执](../{name}/verified.json)'+(f' · [逐人核验依据](../{quality[0]}/首答核验.csv)' if q else '')])
    (out/'结果表.md').write_text('\n\n'.join(md)+'\n','utf8')
    (out/'verified.json').write_text(json.dumps(dict(arms=r['arms'],source=name,quality=quality,hash=sha(out/'结果表.md'),api=0),ensure_ascii=False),'utf8')
if __name__=='__main__':main(Path(sys.argv[1]),*sys.argv[2:])
