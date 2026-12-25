"""Exploratory, masked check of the direction of explicit claims about past results."""
import sys, hashlib, random, csv, json
from collections import Counter
from pathlib import Path
from .train import V4, read, rows, dump, sha


def card(sample):
    s = sample['public'][1]['content'].split('学情记录\n')[1].splitlines()[0]
    return json.loads(s)['可引用历史']


def compact(s):
    return ' '.join(s.split())


def prepare(out, *names):
    root = out.parent
    source = {}
    files = {}
    for name in names:
        meta = read(root / name / 'verified.json')
        p = Path(meta['path'])
        assert sha(p) == meta['source']
        source[meta['arm']] = rows(p)
        files[p.as_posix()] = meta['source']
    assert ''.join(source) in ('SAE', 'CDB')
    dev = V4 / 'pack01/v4/dev.jsonl'
    panel = rows(dev)
    assert sha(dev) == "1bb7eb9dfde07dcefb8694ed018013af5312ff0d15e181660d4ea32a580a1561"
    assert len(panel) == 140 and sum(len(card(x)) for x in panel) == 522
    files[dev.as_posix()] = sha(dev)
    splits = [i % 3 for i in range(140)]
    random.Random(64321).shuffle(splits)
    mapping = []
    for part in range(3):
        d = out / str(part+1)
        d.mkdir()
        order = list(range(140))
        random.SystemRandom().shuffle(order)
        displays = []
        for pos,i in enumerate(order, 1):
            arm = list(source)[(part + splits[i]) % 3]
            z = source[arm][i]
            assert z['id'] == panel[i]['id']
            label = f'{pos:03d}'
            history = card(panel[i])
            content = compact(z['content'])
            history_view = [
                str(j)+' '+q[-2:]+' '+compact(q.split('知识点:')[0]) for j,q in enumerate(history,1)]
            assert all(q.endswith(('正确','错误')) for q in history)
            displays.append('\n'.join(['# '+label, *history_view, '回复 '+content]))
            mapping.append(dict(part=part+1,label=label,arm=arm,i=i+1,id=z['id'],
                text=content,history=history,raw=hashlib.sha256(z['content'].encode()).hexdigest()))
        for offset in range(0,140,10):
            file = d / f'view_{offset//10+1:02d}.txt'
            file.write_text('\n\n'.join(displays[offset:offset+10]),'utf8')
            files[file.as_posix()] = sha(file)
    assert len(mapping) == len(set((x['i'], x['arm']) for x in mapping)) == 420
    dump(out/'mapping.json',mapping)
    files[(out/'mapping.json').as_posix()] = sha(out/'mapping.json')
    dump(out/'plan.json',dict(arms=list(source),inputs=files,students=140,n=420,api=0,seed=64321,
        protocol=sha(Path(__file__).with_name('历史正误复核.md')),code=sha(Path(__file__))))


def collect(out, *names):
    group = {}
    table = []
    files = {}
    for name in names:
        d = out.parent / name
        plan = read(d/'plan.json')
        assert all(sha(Path(k)) == h for k,h in plan['inputs'].items())
        assert plan['protocol'] == sha(Path(__file__).with_name('历史正误复核.md'))
        files[(d/'plan.json').as_posix()] = sha(d/'plan.json')
        mapping = {(x['part'],x['label']):x for x in read(d/'mapping.json')}
        for part in range(1,4):
            file = d/str(part)/'verdict.tsv'
            files[file.as_posix()] = sha(file)
            for row in file.read_text('utf-8-sig').splitlines():
                label,code,loc,phrase = row.split('\t')
                x = mapping.pop((part,label.zfill(3)))
                hist = x['history']
                assert code in {'W','R','T','F','U','N'},(part,row)
                if code == 'N':
                    assert phrase == loc == '-', (part,row)
                else:
                    assert phrase != '-' and phrase in x['text'], (part,row,x['text'])
                    if code != 'U':
                        assert loc.isdigit() and 1 <= int(loc) <= len(hist), (part,row,hist)
                        assert hist[int(loc)-1].endswith('错误' if code in 'WF' else '正确'), (part,row,hist)
                flag = hist[int(loc)-1] if loc.isdigit() and 1<=int(loc)<=len(hist) else ''
                table.append(dict(**x,decision=code,position=loc,quote=phrase,evidence=flag,source=name))
        assert not mapping
    table.sort(key=lambda x:('SABCDE'.index(x['arm']),x['i']))
    for arm in dict.fromkeys(x['arm'] for x in table):
        sub = [x for x in table if x['arm']==arm]
        assert [x['i'] for x in sub] == list(range(1,141))
        cnt = Counter(x['decision'] for x in sub)
        group[arm] = {k:cnt[k] for k in 'WRTFUN'}
    assert len(table) == 140 * len(group)
    dump(out/'records.json',table)
    with (out/'正误证据.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.writer(f)
        w.writerow(['组别','开发行','判定','学情卡位置','原文片段','对应旧题及记录','完整首答'])
        for x in table:
            w.writerow([x['arm'],x['i'],x['decision'],x['position'],x['quote'],x['evidence'],x['text']])
    dump(out/'verified.json',dict(n=len(table),group=group,files=files,records=sha(out/'records.json'),
         csv=sha(out/'正误证据.csv'),code=sha(Path(__file__)),api=0))
    print(group)


if __name__ == '__main__':
    {'prepare':prepare,'collect':collect}[sys.argv[2]](Path(sys.argv[1]), *sys.argv[3:])
