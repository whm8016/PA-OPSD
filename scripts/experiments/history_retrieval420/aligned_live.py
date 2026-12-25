"""Public-only history retrieval. Offline supervision is never an inference input."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.special import softmax

from .live import cc, fields, diagnose, messages, SLOT
from .live_gpu import sha, read
from .official_live import Harness as Frozen
from .official_pool import prepare, prefix
from .aligned_rank import subset

CAP = 8
RULE = 'shared-aps-8+strict-anchors-v1'
GUIDE = ('历史记录是可选例子。只在与本题有直接联系时选用，必要时可对照两道题，也可不引用。'
         '按实际题意选，勿逐条罗列。题号和位置不向学生展示。正误只代表该次作答，'
         '同刻按原序区分，不据此推断解法、错因、用时或熟练程度。')
ENTRY = re.compile(r'\[\d+\]\n(?:填空|单选): [\s\S]*?\n知识点: [^\n]*\n时间: [\dT:.+-]+\n结果: (?:正确|错误)')
PRIVATE = re.compile(r'(?m)^\s*(?:(?:参考|标准|正确)?答案|解析|教师|备课|策略|诊断|金标|参考解析|解题过程)\s*[:：]|^### |^\[\d+\]$')

def validate(row):
    current, history = prefix(row, 'official')
    for t in [current, *history]:
        if not ENTRY.fullmatch(t) or PRIVATE.search(t.split('\n',1)[1]) or any(
                t.count('\n'+k+': ') != 1 for k in ('知识点','时间','结果')):
            raise ValueError('Expected a public LongTutor XES event only')
    return {'sample_id':row.get('sample_id', str(row.get('uid','new'))),
            'question_info':current, 'history_info':history}

def bank(r, weights):
    # An ID is one ranked item. Keep actual occurrence positions for repeat attempts.
    s = subset(r, True)
    if not len(s['pool']):
        return []
    scores = s['x'] @ weights
    grouped = {}
    for t, p in zip(s['pool'], softmax(scores), strict=True):
        entry = grouped.setdefault(t['q'], dict(q=t['q'], positions=[], mass=0., best=-1.))
        entry['positions'].append(t['pos'])
        entry['mass'] += float(p)
        if p >= entry['best']:
            entry.update(best=float(p), pos=t['pos'])
    return sorted(grouped.values(), key=lambda z:(-z['mass'], -z['pos']))

def anchors(r):
    # Same four public rules as trajectory.make_card. Never insert by reading target IDs.
    past = [v for v in cc.make_card(r['now'], r['h'])['evidence'].values()
            if v['qid'] != fields(r['now'])['qid']]
    return list(dict.fromkeys(t['pos'] for t in past))

def select(order, anchor_positions, threshold, cap=CAP):
    if not (0 <= threshold <= 1) or cap < 1:
        raise ValueError('invalid retrieval policy')
    # Preserve distinct historical outcomes. For a repeated ID already covered by
    # an anchor, use that occurrence. No implicit claim about all attempts.
    chosen = []
    mass = 0.
    for rank, entry in enumerate(order, 1):
        positions = [p for p in entry['positions'] if p in anchor_positions]
        if not positions and mass <= threshold and len(chosen) < cap:
            positions = [entry['pos']]
        for p in positions:
            chosen.append((p,rank))
        mass += entry['mass']
    if not set(anchor_positions) <= {p for p,_ in chosen}:
        raise ValueError('anchor absent from public pool')
    if len(chosen) > cap:
        # Keep all public anchors. Fill remaining slots in calibrated ranking order.
        keep = set(anchor_positions)
        for p,_ in chosen:
            if len(keep) < cap:
                keep.add(p)
        chosen = [(p,k) for p,k in chosen if p in keep]
    return [p for p,_ in chosen]

def render(r, weights, model, threshold, depth=None):
    order = bank(r, weights)
    extra = anchors(r)
    if depth is None:
        positions = select(order, extra, threshold)
    else:
        if type(depth) is not int or depth < 1:
            raise ValueError('Invalid global retrieval depth')
        positions = []
        for j, item in enumerate(order):
            forced = [p for p in item['positions'] if p in extra]
            positions.extend(forced or ([item['pos']] if j < depth else []))
        if not set(extra) <= set(positions):
            raise ValueError('Anchor missing')
    selected = [r['h'][i-1] for i in positions]
    card = dict(r['card'])
    card.pop('同题型相关历史', None)
    card[SLOT] = selected
    card['原始历史位置'] = positions
    card['与当前题同刻的历史位置'] = [p for p in positions if p in r['tied']]
    pred = diagnose(r['v'], model)
    public = messages(r['now'], dict(prediction=pred, card=card))
    public[0]['content'] += GUIDE
    return dict(id=r['id'], public=public, prediction=pred, positions=positions,
                chosen=[fields(t)['qid'] for t in selected], anchors=extra,
                bank=order, profile=RULE if depth is None else f'shared-top{depth}+strict-anchors-v1')

def signature(folder):
    from importlib.metadata import version
    root = Path(__file__).resolve().parents[2]
    # Include indirect project dependencies already imported by the frozen implementation.
    import sys
    paths = {Path(m.__file__).resolve() for k,m in list(sys.modules.items())
             if k.startswith('scripts.') and getattr(m,'__file__',None)}
    paths = {p for p in paths if p.is_relative_to(root) and p.suffix=='.py'}
    paths.update([Path(__file__).resolve(),Path(__file__).with_name('aligned_claims.py').resolve()])
    return dict(profile=read(folder/'aps.json')['profile'],code={p.relative_to(root).as_posix():sha(p) for p in sorted(paths)},
                assets={p:sha(folder/p) for p in ('policy.json','paths.json','diagnosis.joblib','release.json','aps.json')},
                dependencies={k:version(k) for k in ('numpy','scipy','scikit-learn','joblib')})

class Harness:
    """Use only bundles built locally from trusted assets. Same profile at train and test."""
    def __init__(self,bundle):
        folder = Path(bundle)
        manifest = read(folder/'aligned.json')
        root = Path(__file__).resolve().parents[2]
        if not manifest['code'] or any(
                not (root/k).resolve().is_relative_to(root) or sha(root/k)!=v for k,v in manifest['code'].items()):
            raise ValueError('Harness code mismatch')
        cur = signature(folder)
        if any(cur[k]!=manifest[k] for k in ('assets','dependencies','profile')):
            raise ValueError('Harness asset mismatch')
        self.base = Frozen(folder)
        policy = read(folder/'aps.json')
        self.threshold = policy['threshold']
        self.weights = policy['weights']
        self.depth = policy.get('depth')
        self.profile = manifest['profile']

    def predict(self,row,answer=None):
        # Upstream must cut the source sequence immediately before the current position.
        r = prepare(validate(row),self.base.paths)
        out = render(r,self.weights,self.base.model,self.threshold,self.depth)
        if out['profile'] != self.profile:
            raise ValueError('Policy and bundle disagree')
        if answer is not None:
            from .aligned_claims import inspect
            result = answer(out['public'])
            out['content'] = result if isinstance(result,str) else result['content']
            out['checks'] = inspect(out['content'],r['now'],r['h'],out['positions'])
        return out

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for k in ('bundle','input','output'):
        parser.add_argument('--'+k,type=Path,required=True)
    args = parser.parse_args()
    harness = Harness(args.bundle)
    with args.input.open(encoding='utf8') as f, args.output.open('x',encoding='utf8') as g:
        for line in f:
            print(json.dumps(harness.predict(json.loads(line)),ensure_ascii=False),file=g)
