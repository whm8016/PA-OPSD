"""Offline audit of the actual target texts, keeping both anonymized verdicts."""
from collections import Counter
from pathlib import Path
import csv
import sys
from .train import sha, read, rows, dump
from .polarity import compact, card


def main(out, before, after):
    root = out.parent
    files = {}
    def source(folder):
        p = root/folder/'decisions.json'
        files[folder] = sha(p)
        assert read(p.parent/'verified.json')['data'] == files[folder]
        return read(p)
    raw, clean = source(before), source(after)
    audit = root/'materials03/audit.jsonl'
    files['audit'] = sha(audit)
    assert files['audit'] == read(audit.parent/'manifest.json')['audit']
    targets = rows(audit)
    for arm in 'ABCDE':
        job = root/(arm+'_full01_gpu')
        p = job/'payload/fit.jsonl'
        if not p.exists():
            p = root/(arm+'_full01/payload/fit.jsonl')
        files[arm] = sha(p)
        assert files[arm] == read(p.parent/'bind.json')['sha']['fit.jsonl'] == read(job/'config.json')['files']['fit.jsonl']
        for x, y in zip(rows(p), clean, strict=True):
            assert x['id']==y['id'] and compact(x['content'])==y['response'] and card(x)==y['history']
    stats = {}
    for label, d in [('原稿',raw), ('清洗',clean)]:
        stats[label] = dict(Counter(q['code'] for q in d))
        assert len(d)==128 and not any(q['code'] in 'FWR' for q in d)
    assert stats['清洗']=={'T':85,'N':40,'?':1,'U':2}
    assert [v['i'] for v in clean if v['code']=='U']==[24,108]
    assert [v['i'] for v in clean if v['code']=='?']==[89]
    changed = Counter()
    paired = out/'清洗前后证据.csv'
    with paired.open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['固定128序号','训练池原索引','原稿标签','清洗标签','原稿引文1','原稿引文2',
                    '清洗引文1','清洗引文2','原稿','清洗稿','卡内旧题','本轮指定记录'])
        for i,(a,b,t) in enumerate(zip(raw,clean,targets,strict=True),1):
            assert a['i']==b['i']==i and a['id']==b['id']==t['id'] and a['history']==b['history']
            assert a['response']==compact(t['original']) and b['response']==compact(t['revised'])
            changed[a['code']+b['code']]+=1
            w.writerow([i,t['train_index'],a['code'],b['code'],a['v1']['quote'],a['v2']['quote'],
                        b['v1']['quote'],b['v2']['quote'],t['original'],t['revised'],
                        '\n\n'.join(b['history']),str(b['selected'])])
    assert sum(x['mentions_wrong'] for x in clean)==12
    assert all(x['code']=='N' for x in clean if x['mentions_wrong'])
    assert sum(v[1]=='错误' for x in clean for v in x['selected'])==13
    text=['# 训练示范中对旧题正误的说法','',
          '同一批 128 人，逐条对照同一张可见学情卡。原稿、清洗稿分别由两名独立模型审阅，各自打乱顺序。只统计双方判断和卡内位置均一致的记录。两次审阅的分歧保留原样。已逐一核对五组训练包的示范正文、学生标识与卡内旧题。','',
          '|版本|明确称答对且有据 T|明确称答错且有据 F|错说成对 W|对说成错 R|定位有歧义 U|未明说 N|分歧 ?|',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for label, t in stats.items():
        text.append('|'+'|'.join([label]+[str(t.get(k,0)) for k in 'TFWRUN?'])+'|')
    text += ['', f"原稿中没有明说正误、清洗稿中明确称答对且有据的有 {changed['NT']} 人。反向有 {changed['TN']} 人。两稿都明确称答对且有据的有 {changed['TT']} 人。这说明清洗改变了监督用语的分布。只凭两份文本的差别无法估计它对模型的因果影响。",'',
        '本轮 D、E 备课材料明确标记的 13 次答错记录涉及 12 人。这 12 人的示范都没有明说旧题正误。一人只评最高优先级的断言，F 为零不等于全文中没有讨论困难，也不等于参考稿在数学、策略或措辞上完美。','',
        '## 需要具体化的引用','',
        '- 固定训练第 24 人。示范称“你之前做对的那道求除数的题”。卡内有 17 除以未知数等于 4 余 1 的正确记录，也有由商和余数求最小除数的错误记录。备课选的是第一条。示范可以直接说“之前那道 17 除以一个数，商 4 余 1 的题”。',
        '- 第 108 人。示范说“你之前答对过一道数回题”。卡里两道数回题一对一错，备课能定位到正确的那道。说“之前练过判断方格连线的数回题”可保留联系。“答对过一道”本身有证据，U 只表示复核时无法从题意唯一定位。',
        '- 第 89 人。对应记录正确，审阅者对“你挑战成功了”是否明确宣称答对有分歧。原稿第 61、109、125 人也保留分歧。','',
        '上述例子供后续版本核对。此次没有修改任何已冻结标签或重写已训结果。原稿的其他风险和正式评分均不在本表判定范围内。','',
        f'[逐条对照](清洗前后证据.csv) · [原稿](../{before}/示范中的正误陈述.csv) · [清洗稿](../{after}/示范中的正误陈述.csv) · [判定说明](../../../../scripts/experiments/v4_opsd128/历史正误复核.md)']
    (out/'README.md').write_text('\n'.join(text)+'\n','utf8')
    dump(out/'verified.json', dict(n=128,stats=stats,changed=dict(changed),inputs=files,
         paired=sha(paired),report=sha(out/'README.md'),api=0,code=sha(Path(__file__))))
    print(stats,changed)


if __name__=='__main__':
    main(Path(sys.argv[1]),*sys.argv[2:])
