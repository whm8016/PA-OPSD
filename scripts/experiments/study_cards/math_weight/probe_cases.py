"""Explain actual opening changes, preserving all mismatches between readout and generation."""
from .pack import *
from ...tutor_repair.task import split,H
from .mechanism import stats
from ..lesson_rank.pack import FOLDERS
from collections import Counter
import json

def run(out):
    out.mkdir();src=BASE/'probe_stats01'
    assert verify(src)['stage']=='probe01'
    older=read(BASE/'clock02/checked.jsonl');dev=read(BASE/'panel01/dev.jsonl')
    report={};parts=['# 原卡和推迟 30 天后的开头','','固定前文的概率与原卡自由生成分开看。每份仅生成前 16 个词元。原卡开头与旧 192 词元生成逐词核对。','','记录时间为当前题时间，天数是卡片汇总项。末尾不完整的题号或字由 16 词元上限造成。','']
    for path in FOLDERS[:2]:
        k=path.name
        rows=read(src/(k+'.jsonl'))
        total=Counter();disagreements=[]
        label={'uniform':'联合 42','sft420':'继续 SFT 42'}[k]
        parts+=['## '+label,'']
        for r,t,x,orig in zip(rows,older,dev,read(path/'generate/responses.jsonl'),strict=True):
            assert x['id']==t['id']==r['id']==orig['id']
            assert r['old'] and t[k]['text']==orig['content']
            current,card,_=split(x)
            before=r['original'];after=r['delay']
            for key in ['original','delay']:
                y=r[key]
                assert y['follows'] and y['text'].startswith('小同学，') and y['text'].startswith('小同学，刚才')==y['open']==y['word']
                if not y['match']:disagreements.append(dict(ordinal=t['j'],arm=k,view=key,**y))
            total['open_'+str(int(before['open']))+str(int(after['open']))]+=1
            if t[k]['stale']:
                total['stale']+=1
                total['stale_delay']+=int(after['open'])
                total['stale_recent_gap']+=int(card['距最近相关作答天数'] is not None and card['距最近相关作答天数']<1)
            def fmt(a):
                v=r[a]
                return f"{100*v['prob']:.2f}%"
            line=' · '.join(fmt(a) for a in ['original','delay','calendar','gap','translation'])
            parts += [f"### 第 {t['j']} 人，题 {x['q']}",'',
                '原卡、推迟、只改日期、只改间隔、整体平移，固定前文后“刚才”概率依次为 '+line+'。','',
                '~~~text','原卡　'+before['text'],'推迟　'+after['text'],'~~~','']
        report[k]=dict(total=total,disagree=len(disagreements))
        write(out/(k+'_different.jsonl'),disagreements)
    (out/'时间干预原文.md').write_text('\n'.join(parts),'utf8')
    save(out/'results.json',report)
    print(report)
if __name__=='__main__':run(BASE/sys.argv[1])
