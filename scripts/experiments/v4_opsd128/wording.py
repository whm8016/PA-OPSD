"""Literal markers in the source texts, supervision, and decoded first answers."""
from pathlib import Path
from collections import Counter
import csv, re, sys
from .train import V4, B, read, rows, sha, dump

MARKERS = {
    "greeting": r"^\s*小同学",
    "repeated": r"小同学[\s\S]*小同学",
    "only_greeting": r"^\s*小同学[\s，,。！!？?、：:~～…]*$",
    "recent": r"刚才|刚刚",
    "previous": r"之前",
    "number": r"题号|题\s*[0-9]+|第\s*[0-9]+\s*题|[\[【]\s*[0-9]+\s*[\]】]|question_[0-9]+",
    "right": r"[答做算]对",
    "wrong": r"[答做算]错",
}


def scan(text):
    return {k: int(bool(re.search(pattern, text))) for k, pattern in MARKERS.items()}


def main(out, analysis):
    root = out.parent
    m = root / 'materials03'
    conf = read(m / 'config.json')
    audit = m / 'audit.jsonl'
    assert sha(audit) == read(m / 'manifest.json')['audit']
    original = B / 'gold_card_audit_20261224_r1/v4_01/rows.jsonl'
    cleaned = V4 / 'pack01/v4/sft420.jsonl'
    dev = V4 / 'pack01/v4/dev.jsonl'
    for fp in (original, cleaned, dev):
        assert sha(fp) == conf['files'][fp.as_posix()]
    src = root / analysis / 'responses.jsonl'
    cfg = read(src.parent / 'verified.json')
    assert sha(src) == cfg['response_file']
    pool = {x['id']: x['gold'] for x in rows(original)}
    target = {x['id']: x['content'] for x in rows(cleaned)}
    assert len(pool) == len(target) == 420 and pool.keys() == target.keys()
    fit = rows(audit)
    assert len(fit) == len(set(x['id'] for x in fit)) == 128
    assert all(pool[x['id']] == x['original'] and target[x['id']] == x['revised'] for x in fit)
    texts = {'原稿420': [pool[k] for k in target], '清洗420': list(target.values()),
             '原稿128': [x['original'] for x in fit], '清洗128': [x['revised'] for x in fit]}
    answers = rows(src)
    panel = rows(dev)
    assert len(answers) == 140 * len(cfg['arms'])
    for arm in cfg['arms']:
        subseq = [x for x in answers if x['arm'] == arm]
        assert [x['i'] for x in subseq] == list(range(1, 141))
        assert [x['id'] for x in subseq] == [x['id'] for x in panel]
        texts[arm] = [x['text'] for x in subseq]
    result = {}
    with (out / '逐条匹配.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['组别','行','字数','称呼开头','重复称呼','仅称呼','刚才或刚刚','之前','疑似题号','答做算接对','答做算接错','匹配的题号写法'])
        for key, arr in texts.items():
            stats = Counter()
            for i, text in enumerate(arr, 1):
                flags = scan(text)
                stats.update(flags)
                w.writerow([key, i, len(text), *flags.values(), ' / '.join(re.findall(MARKERS['number'], text))])
            result[key] = dict(n=len(arr), shortest=min(map(len, arr)), **stats)
    table = ['# 称呼、时间词与题号写法', '',
             '|文本|总数|小同学开头|重复称呼|仅有称呼|刚才或刚刚|之前|疑似题号|答做算接对|答做算接错|最短字符数|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k, z in result.items():
        table.append('|'+'|'.join(map(str, [k, z['n'], *(z[x] for x in MARKERS), z['shortest']]))+'|')
    table += ['', '每份文本在每列至多计一次。420 为原训练池，128 是其中固定子集，字数按 Python 字符串长度含标点换行。S 是第一轮起点。开发集各组逐人对应。', '',
              '题号列匹配“题号”、题加数字、第几题的阿拉伯数字写法、方括号包住的整数、question_ 加数字。可能命中普通小问，未覆盖所有变体。“之前”一列只记录用词。历史是否真实、数学有无错误、回答是否完整仍需另核。', '',
              '“答做算接对”涵盖答对、做对、算对。接错同理。这些写法也可能是鼓励学生或谈论当前题，不能当作提及旧题的次数。', '',
              '本表检查文字形式，不把称呼当成错误，也不据不同组的词频推断训练成因。[逐条匹配](逐条匹配.csv)']
    (out / 'README.md').write_text('\n'.join(table)+'\n', encoding='utf8')
    files = [Path(__file__), src, audit, original, cleaned, dev, out/'逐条匹配.csv', out/'README.md']
    dump(out / 'verified.json', dict(analysis=analysis, patterns=MARKERS, result=result,
                                     files={p.as_posix():sha(p) for p in files}, api=0))
    print('\n'.join(table[:4+len(result)]))


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
