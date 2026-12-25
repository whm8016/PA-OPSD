"""Recompute the teaching comparisons without sending any request."""
import sys, csv, json
from .panel import root,read,obj,sha,arms,dump,it
from .analysis import names,cols,versus
def fmt(v):
    return f"{v:.3f}" if v is not None else '缺'
def contrast(v):
    return [str(v['n']),str(v['paired']),str(v['q']),f"{v['delta'][0]:+.3f}",f"[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]",'/'.join(map(str,v['win_tie_loss'])),f"{v['delta'][-1]:+.3f}"]
def tables(out):
    s=obj(out/'summary.json')
    lines=['# 教师端配对统计','','仅比较冻结教师对同一名学生写的反馈。学生训练和独立测试尚未进行。表中差值为前组减后组，整体分由裁判单独给出。','']
    def table(header,rows):
        lines.extend(['|'+'|'.join(header)+'|','|:---|'+'---:|'*(len(header)-1)])
        for row in rows: lines.append('|'+'|'.join(row)+'|')
        lines.append('')
    table(['组别']+cols+['含方括号数字'],[[a+' '+names[a],*map(fmt,s['arm'][a]['mean']),str(s['numbers'][a])] for a in arms])
    head=['对照','人数','有效配对','当前题数','均分差','按题 95% 区间','升/平/降','整体分差']
    table(head,[[k,*contrast(s['effects'][k])] for k in versus])
    lines.extend(['## 有匹配与无匹配','','预先指定的两项比较为全体 M−E 与有匹配 M−N。其余是解释性分析。组内样本较少，区间未作多重校正。未测题仅指上一轮 16 道当前题之外的题，仍来自同一训练池。',''])
    table(['条件',*arms],[[k]+[fmt(z['means'][a][0]) for a in arms] for k,z in s['groups'].items()])
    for k,z in s['groups'].items():
        lines+=['### '+k,'']
        table(head,[[a,*contrast(z['effects'][a])] for a in ('M-E','M-N','N-O','M-C')])
    lines+=['## 缺测的影响','','差值与区间来自有效配对。另将缺测端逐一按最低 1 分、最高 5 分代入，计算全体均差的可能范围。共用同一次输出和评分请求的两个位置差值固定为零。这是缺测边界，不是置信区间。','']
    table(['样本','有效 / 全部','最低均差','最高均差'],[[name,str(v['paired'])+' / '+str(v['n']),*[f'{x:+.3f}' for x in v['bounds']]] for name,v in [('全体 '+k,s['effects'][k]) for k in versus]+[('匹配 M-N',s['groups']['有匹配']['effects']['M-N'])]])
    lines+=['## 各维度的差异','']
    table(['样本与对照']+cols,[[name,*[f'{x:+.3f}' for x in v['delta']]] for name,v in [('全体 '+k,s['effects'][k]) for k in versus]+[('匹配 M-N',s['groups']['有匹配']['effects']['M-N'])]])
    lines+=['## 逐题平均差','']
    table(['题号',*versus],[[q]+[fmt(s['effects'][k]['per_q'].get(q)) for k in versus] for q in sorted(s['effects']['M-E']['per_q'],key=int)])
    (out/'配对统计.md').open('x',encoding='utf8').write('\n'.join(lines))
def offline(out):
    left={(v['i'],v['arm']):v['content'] for v in read(root/'gpu01/result/responses.jsonl')}
    right={v['i']:v['content'] for v in read(root/'gpuanchor01/result/responses.jsonl')}
    assert len(right)==54
    with (out/'本题步骤复核.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['行号','本题','题干','新选成功旧题','原提示','替换提示','原始 M','步骤 T（未评分）'])
        cards={x['row']:x for x in read(root/'plananchor01/cases.jsonl')}
        for r in read(root/'plan01/cases.jsonl'):
            i=r['row']
            w.writerow([i,r['qid'],it[r['qid']]['stem'],it[r['new']]['stem'] if r['new'] else '',cards[i]['before'],cards[i]['after'].strip(),left[i,r['slots']['M']],right[i]])
if __name__=='__main__':
    out=root/sys.argv[1]
    tables(out);offline(out)
