"""Compare visible records and literal greedy response prefixes, with no generated probes."""
import csv
import sys
import hashlib
from pathlib import Path
from collections import Counter
from .train import read, rows, sha, dump, V4
from .polarity import card, compact
from .risks import timestamp
from ..tutor_evolve20.lesson import engine


def unmatched(a, b):
    i = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return i, a[i:i+1], b[i:i+1]


def compare(out, analysis, claim):
    base = out.parent
    vs = read(base / analysis / 'verified.json')
    marked = base / claim / 'records.json'
    assert sha(marked) == read(marked.parent / 'verified.json')['records']
    dev = V4 / 'pack01/v4/dev.jsonl'
    assert sha(dev) == vs['roster']
    panel = rows(dev)
    source = {g: Path(v['source']) for g, v in vs['group'].items()}
    assert all(sha(p) == vs['group'][g]['answers_sha'] for g,p in source.items())
    raw = {g: rows(p) for g,p in source.items()}
    verdict = {(r['arm'], r['i']): r for r in read(marked)}
    arms = vs['arms']
    assert len(verdict) == len(arms) * 140 == len(read(marked))
    tok = engine()
    assert [tok.decode([i]) for i in (32664,28726,106670)] == ['对','错','错了']
    strata = Counter()
    events = {}
    for i, case in enumerate(panel, 1):
        h = card(case)
        strata[''.join(sorted(set(r[-2:] for r in h))) or '空'] += 1
        for g in arms:
            r = verdict[g, i]
            x = raw[g][i-1]
            assert r['id'] == x['id'] == case['id']
            assert x['prompt'] == raw['S'][i-1]['prompt']
            assert r['raw'] == hashlib.sha256(x['content'].encode('utf-8')).hexdigest()
            assert compact(tok.decode(x['tokens'], skip_special_tokens=True)) == r['text']
            assert r['history'] == h
            if r['decision'] in 'FW':
                old = h[int(r['position'])-1]
                assert old == r['evidence'] and old.endswith('错误') and r['quote'] in r['text']
                seconds = int((timestamp(case['public'][1]['content'])-timestamp(old)).total_seconds())
                assert seconds >= 0
                events[g, i] = (r['position'], old, seconds)
    data = []
    info = {}
    for new in arms[1:]:
        for ref in arms[:arms.index(new)]:
            key = new+'-'+ref
            counts = Counter()
            for i in range(1,141):
                a, b = (verdict[g, i] for g in (new,ref))
                if a['decision'] == 'W':
                    counts['new_W'] += 1
                if a['decision'] not in 'FW' or b['decision'] not in 'FW':
                    continue
                if events[new,i] != events[ref,i]:
                    continue
                counts['same_wrong_record'] += 1
                direction = b['decision'] + a['decision']
                counts[direction] += 1
                if direction[0] == direction[1]:
                    continue
                r, old, dt = events[new,i]
                u,v = (raw[g][i-1]['tokens'] for g in (new,ref))
                j,x,y = unmatched(u,v)
                first,second = tok.decode(x),tok.decode(y)
                prefix = tok.decode(u[:j])
                assert u[:j] == v[:j]
                literal = {first,second} in ({'对','错'},{'对','错了'}) and prefix.endswith(('答','做','算'))
                if literal:
                    assert (direction == 'FW') == (first == '对')
                    counts[direction+'_identical'] += 1
                if dt>0: counts[direction+'_earlier'] += 1
                data.append(dict(key=key,index=i,direction=direction,position=r,event=old,
                                 age=dt,identical=literal,common_tokens=j,prefix=prefix,
                                 prior_token=second,after_token=first,prior=b['quote'],after=a['quote']))
            assert counts['same_wrong_record'] == sum(counts[t] for t in ('WW','WF','FW','FF'))
            info[key] = dict(counts)
    assert strata == {'正确错误':113,'空':2,'错误':1,'正确':24}
    linked = out / '同次作答的说法变化.csv'
    with linked.open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['后组减前组','开发行','前后方向','卡内位置','旧题原文','相隔秒数','仅在对错词元处分叉',
                    '共同生成词元数','共同前文','前组下一词','后组下一词','前组引文','后组引文'])
        for t in data:
            w.writerow(list(t.values()))
    lines=['# 两组指向卡上同一次错误记录时，正误判断如何变化','',
           '每组均为 140 份独立首答。113 人卡内有正确和错误记录，24 人只有正确，1 人只有错误，2 人无可引用记录。固定同一人和卡内位置，再逐字比较该次作答的题面、时间和结果。只计两组均明确指向同一次错误记录的人。','',
           '|前组 → 后组|同次错题|都说错|都说对|如实说错 → 误称答对|其中严格更早|其中首次分叉在对错词|误称答对 → 如实说错|',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,c in info.items():
        lines.append('|'+'|'.join([k[2]+' → '+k[0]]+[str(c.get(z,0)) for z in
            ('same_wrong_record','FF','WW','FW','FW_earlier','FW_identical','WF')])+'|')
    lines += ['', '前组和后组仅表示比较顺序。各续训组独立从 S 出发。表中同一条记录依赖匿名审阅对题意的判断，存在误配可能。只观察两组都谈到该次作答的人会产生选择偏差。全组风险请看 140 人统计。','',
              '首次分叉使用评测时的实际生成词元。两边输入和前文词元逐个相同，下一词恰好一边是“对”，另一边是“错”或“错了”。这一步无需拼接前文，也没有变更学生卡。不能据此区分教师、示范和随机训练轨迹的独立影响。','']
    for x in data:
        if x['key']=='E-S' and x['identical'] and x['direction']=='FW':
            lines.append(f"- 开发第 {x['index']} 人，两组共有 {x['common_tokens']} 个生成词元。共同前文“{x['prefix']}”，S 接“{x['prior_token']}”，E 接“{x['after_token']}”。")
    lines += ['', '[逐条记录](同次作答的说法变化.csv) · [全部首答正误证据](../'+claim+'/正误证据.csv)']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    dump(out/'verified.json',dict(arms=arms,students=140,summaries=info,strata=dict(strata),
         evidence=sha(linked),records=sha(marked),comparison=sha(base/analysis/'verified.json'),
         inputs={k:sha(p) for k,p in source.items()},code=sha(Path(__file__)),api=0))
    print('E-S',info['E-S'],'E-A',info['E-A'])


if __name__=='__main__':
    compare(Path(sys.argv[1]),*sys.argv[2:])
