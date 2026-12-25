"""Read-only audit after separate editing and retrieval. No feedback to retrieval."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from ..history_retrieval420.v5_visibility import HIST, POS, parse, qid, rows, save, sha, write


def indexed(path):
    data = rows(path)
    result = {x['id']: x for x in data}
    if len(result) != len(data) or not result or not all(result):
        raise ValueError(f"Missing or duplicate sample key in {path}")
    return result


def inspect(item, gold, card, label):
    head, body, _ = parse(card['public'])
    shown = body[HIST]
    positions = body[POS]
    if (head.strip() != '当前题\n' + item['current'] or positions != card['positions']
            or len(shown) != len(positions) or len(set(positions)) != len(positions)
            or any(not 1 <= p <= card['history_size'] for p in positions)):
        raise ValueError(f"Card mismatch for {card['id']}")
    refs = set(map(str, item['ref']))
    needed = item['needed']
    visible = {qid(e) for e in shown}
    used = {qid(e) for e in needed}
    if not all(isinstance(s, str) and s.strip() for s in (gold['content'], label['content'])):
        raise ValueError('Empty target')
    if not refs:
        relation = '无明确题号'
    elif not used:
        relation = '修订稿无标注事件'
    elif refs == used:
        relation = '题号集合相同'
    elif refs & used:
        relation = '部分重合'
    else:
        relation = '题号完全不同'
    return dict(id=item['id'], relation=relation, original_ids=sorted(refs),
                revised_ids=sorted(used), visible_ids=sorted(visible),
                omitted_visible=sorted((refs - used) & visible),
                missed_original=sorted(refs - visible),
                missing_events=list((Counter(needed) - Counter(shown)).elements()),
                gold=gold['content'], revised=label['content'], current=item['current'],
                evidence=needed, shown=shown, positions=positions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'original', 'revised', 'evidence', 'cards'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    paths = [a.original, a.revised, a.evidence, a.cards]
    write(a.out/'config.json', dict(inputs={str(f): sha(f) for f in paths},
                                    script=sha(Path(__file__)), api=0, gpu=0))
    gold, revised, evidence, cards = map(indexed, paths)
    if not gold.keys() == revised.keys() == evidence.keys() == cards.keys():
        raise ValueError('Different populations. No inner join allowed.')
    protocols = {c['protocol'] for c in cards.values()}
    if len(protocols) != 1 or not all(protocols):
        raise ValueError('Mixed or missing card versions')
    data = [dict(i=i, **inspect(evidence[k], gold[k], cards[k], revised[k]))
            for i, k in enumerate(revised, 1)]
    save(a.out/'rows.jsonl', data)
    with (a.out/'review.csv').open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['训练行','题号对比','原稿题号','修订题号','卡内题号','卡上有但修订没用的原题号',
                    '卡外原题号','修订缺证次数','原稿','修订稿'])
        for x in data:
            w.writerow([x['i'], x['relation'], *['、'.join(x[k]) for k in
                        ('original_ids','revised_ids','visible_ids','omitted_visible','missed_original')],
                        len(x['missing_events']), x['gold'], x['revised']])
    stats = dict(n=len(data), protocol=protocols.pop(), groups=Counter(x['relation'] for x in data),
                 original_ids=sum(len(x['original_ids']) for x in data),
                 missing_ids=sum(len(x['missed_original']) for x in data),
                 missed_people=sum(bool(x['missed_original']) for x in data),
                 evidence=sum(len(x['evidence']) for x in data),
                 missing_events=sum(len(x['missing_events']) for x in data),
                 omitted_visible_people=sum(bool(x['omitted_visible']) for x in data),
                 omitted_by_group=Counter(x['relation'] for x in data if x['omitted_visible']))
    write(a.out/'status.json', stats)
    print(stats)
    if stats['missing_events']:
        raise ValueError("Some annotated events are absent. See review.csv before pairing.")


if __name__ == '__main__':
    main()
