"""Read-only projection for the teaching-v4 card. Only public goes to Qwen."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

B = Path('outputs/pa_opsd')
V = B / 'teaching_v4_sft420_20261223_r1'
R = B / 'harness_rank_20261223_r1'
RAW = B / 'live_harness_20261222_r1/pool01/public.jsonl'
ARMS = ('first', 'main', 'full')
MAIN = '主选题条数（按顺序在前，其余为补充记录）'
HINT, HIST, POS, REL, TIED = '主选题核对提示', '可引用历史', '原始历史位置', '对应知识关系', '与当前题同刻的历史位置'
MARK = '\n学情记录\n'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding='utf8') as handle:
        return list(map(json.loads, handle))


def write(path, obj):
    with path.open('x', encoding='utf8') as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)


def save(path, data):
    with path.open('x', encoding='utf8') as handle:
        for x in data:
            print(json.dumps(x, ensure_ascii=False), file=handle)


def parse(public):
    sys, user = public
    if sys['role'] != 'system' or user['role'] != 'user':
        raise ValueError('Unexpected message roles')
    prefix, body = user['content'].split(MARK)
    line, tail = body.split('\n', 1)
    return prefix, json.loads(line), tail


def qid(event):
    return event.split(']')[0][1:]


def project(record, arm):
    """Project a fresh teaching.Harness.predict record, retaining event IDs and order."""
    if arm not in ARMS or 'response' in record:
        raise ValueError('Need a fresh prediction and a supported visibility profile')
    x = deepcopy(record)
    prefix, card, tail = parse(x['public'])
    ids, main = x['positions'], x['main']
    if (card[POS] != ids or ids != main + x['support'] or len(set(ids)) != len(ids)
            or card[MAIN] != len(main) or len(card[HINT]) != len(main)
            or not set(card[TIED]) <= set(ids)
            or not len(ids) == len(card[HIST]) == len(card[REL])):
        raise ValueError('Inconsistent event fields')
    if arm == 'full':
        return x
    keep = main[:1 if arm == 'first' else 2]
    n = len(keep)
    for field in (POS, HIST, REL, HINT):
        card[field] = card[field][:n]
    if len(set(map(qid, card[HIST]))) != n:
        raise ValueError('Duplicate primary question, resolve the attempt before projection')
    card[MAIN] = n
    card[TIED] = [i for i in card[TIED] if i in keep]
    x['public'][1]['content'] = prefix + MARK + json.dumps(card, ensure_ascii=False) + '\n' + tail
    x.update(main=keep, support=[], positions=keep.copy(), source_protocol=x['protocol'])
    x['protocol'] = hashlib.sha256(f"visibility-v1/{arm}/{x['source_protocol']}".encode()).hexdigest()
    return x


def build(out):
    paths = [Path(__file__), RAW, R/'final02/bundle/binding.json']
    for split, file in [('dev', 'dev'), ('train', 'sft420')]:
        paths += [R/f'final02/{split}.jsonl', V/f'pack01/v4/{file}.jsonl']
    write(out/'config.json', dict(sha={str(p): sha(p) for p in paths}, api=0, gpu=0, arms=ARMS))
    raw = {r['sample_id']: r['messages'][1]['content'] for r in rows(RAW)}
    status = {}
    for arm in ARMS:
        (out/arm).mkdir()
    for split, file, size in [('dev', 'dev', 140), ('train', 'sft420', 420)]:
        records = {z['id']: z for z in rows(R/f'final02/{split}.jsonl')}
        ordered = rows(V/f'pack01/v4/{file}.jsonl')
        assert len(records) == len(ordered) == len(set(z['id'] for z in ordered)) == size
        panels = {arm: [] for arm in ARMS}
        for frozen in ordered:
            r = records[frozen['id']]
            assert r['protocol'] == sha(R/'final02/bundle/binding.json')
            assert r['public'] == frozen['public'] and r['prediction'] == frozen['prediction']
            text = raw[r['id']]
            now = text.split('### CURRENT QUESTION\n')[1].split('\n\n### MEMORY QUERIES')[0]
            history = re.findall(r'(?ms)^\[\d+\]\n.*?^结果: (?:正确|错误)', text)[:199]
            assert len(history) == 199
            date = lambda t: t.split('\n时间: ')[1].split('\n')[0]
            assert all(date(t) <= date(now) for t in history)
            for arm in ARMS:
                x = project(r, arm)
                prefix, c, tail = parse(x['public'])
                assert prefix == '当前题\n' + now
                assert c[HIST] == [history[j-1] for j in x['positions']]
                assert all(1 <= j <= 199 for j in x['positions'])
                assert all(qid(t) != qid(now) for t in c[HIST])
                assert set(c[TIED]) == {j for j in x['positions'] if date(history[j-1]) == date(now)}
                assert x['public'][0] == r['public'][0] and tail == parse(r['public'])[2]
                panels[arm].append({key: x[key] for key in ('id', 'prediction', 'public')})
        for arm, panel in panels.items():
            path = out/arm/f'{split}.jsonl'
            save(path, panel)
            status[str(path)] = dict(n=size, sha=sha(path), visible=sum(len(parse(q['public'])[1][HIST]) for q in panel))
    write(out/'status.json', status)
    print(json.dumps(status))


def collision_info(card):
    """Group by question but preserve distinct attempts and response polarity."""
    attempts = {}
    for p, t in zip(card[POS], card[HIST], strict=True):
        attempts.setdefault(qid(t), []).append(dict(position=p, result=t.rsplit('结果: ', 1)[-1],
                                                   time=t.split('\n时间: ')[1].split('\n')[0]))
    return {k: sorted(v, key=lambda e: e['position']) for k, v in attempts.items() if len(v) > 1}


def check_response(source, arm, raw, reply):
    """Rebuild input, verify actual messages, then run the existing review-only checker."""
    from .aligned_live import validate
    from .rank_harness import audit
    x = project(source, arm)
    public_row = validate(raw)
    if (public_row['sample_id'] != x['id'] or reply['id'] != x['id'] or reply['public'] != x['public']
            or reply.get('protocol', x['protocol']) != x['protocol']):
        raise ValueError('Mismatched student, projected profile or actual messages')
    prefix, card, _ = parse(x['public'])
    history = public_row['history_info']
    if (prefix != '当前题\n' + public_row['question_info']
            or any(not 1 <= i <= len(history) for i in x['positions'])
            or card[HIST] != [history[i-1] for i in x['positions']]):
        raise ValueError('Visible event does not match public prefix')
    report = audit(x, public_row, reply['content'])
    report['repeated_attempts'] = collision_info(card)
    report['review_only'] = True
    return report


def audit_panels(out, build_dir):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354', local_files_only=True)
    paths = [Path(__file__), RAW, V/'history01/annotated.jsonl', V/'pack01/v4/tokens.jsonl',
             V/'pack01/v4/sft420.jsonl', build_dir/'status.json']
    for split in ('train','dev'):
        paths.extend([R/f'final02/{split}.jsonl', R/f'final_audit01/{split}.jsonl'])
        paths.extend(build_dir/arm/f'{split}.jsonl' for arm in ARMS)
    write(out/'config.json', dict(api=0, gpu=0, sha={str(p):sha(p) for p in paths}))
    tokens = {x['id']:x for x in rows(V/'pack01/v4/tokens.jsonl')}
    raw = {r['sample_id']:r for r in rows(RAW)}
    answers = {r['id']:r for r in rows(V/'history01/annotated.jsonl')}
    answers.update({r['id']:r for r in rows(V/'pack01/v4/sft420.jsonl')})
    assert len(tokens)==len(answers)==560
    status = {}
    checker = {}
    issues = []
    token_rows = []
    assert sha(build_dir/'full/dev.jsonl') == sha(V/'pack01/v4/dev.jsonl')
    for split, n in [('train',420),('dev',140)]:
        frozen = {x['id']:x for x in rows(R/f'final02/{split}.jsonl')}
        refs = {x['id']:x for x in rows(R/f'final_audit01/{split}.jsonl')}
        panels = {k:rows(build_dir/k/f'{split}.jsonl') for k in ARMS}
        assert len(refs) == len(frozen) == n
        assert all(len(p)==n for p in panels.values())
        counts = {arm:Counter() for arm in ARMS}
        for i, base in enumerate(panels['full'], 1):
            sid = base['id']
            src = frozen[sid]
            ref = refs[sid]
            old = answers[sid]
            body = old['content']
            check = None
            if split == 'dev':
                assert old['history']==parse(base['public'])[1][HIST] and old['positions']==src['positions']
                check = check_response(src, 'full', raw[sid], dict(**base, content=body))
                assert check['content'] == body
                auto = check['checks']
                checker.setdefault(old['category'], Counter()).update(
                    [auto['verdict'], 'review' if auto['requires_review'] else 'no_review'])
            variants = {}
            for arm in ARMS:
                c = counts[arm]
                actual = panels[arm][i-1]
                projected = project(src, arm)
                assert actual == {k:projected[k] for k in ('id','public','prediction')}
                assert not (actual.keys() & {'content', 'label','ref','gold'})
                assert projected['prediction']==src['prediction'] and projected['strategy']==src['strategy']
                _, card, _ = parse(actual['public'])
                prompt = tokenizer.apply_chat_template(actual['public'], tokenize=False, add_generation_prompt=True)
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                assert arm!='full' or ids==tokens[sid]['prompt']
                token_rows.append(dict(split=split,row=i,id=sid,arm=arm,prompt=ids))
                history = card[HIST]
                collisions = collision_info(card)
                mixed = [q for q,ev in collisions.items() if len({e['result'] for e in ev})>1]
                missing = sorted(set(ref['needed'])-set(history))
                refs_all = set(ref['ref'])
                shown = set(map(qid,history))
                c.update(n=1,visible=len(history),empty=not history,repeated=bool(collisions),
                    mixed=bool(mixed),same_time=sum(1 for _ in card[TIED]),changed=actual!=base,
                    token_sum=len(ids),ref_hit=len(refs_all&shown),ref_all=bool(refs_all) and refs_all<=shown,
                    ref_any=bool(refs_all&shown),numbered=bool(refs_all),numbers=len(refs_all))
                c['max_prompt']=max(c['max_prompt'],len(ids))
                if split=='train':
                    c.update(supervised_people=bool(ref['needed']),supervised_events=len(ref['needed']),
                             missing_people=bool(missing),missing_events=len(missing))
                    c['max_prompt_target']=max(c['max_prompt_target'],len(ids)+len(tokens[sid]['target']))
                    assert ids+tokens[sid]['target']==tokenizer.encode(
                        prompt+body+tokenizer.eos_token,add_special_tokens=False)
                    exposure=None
                else:
                    selected = set(old['selected'])
                    overlap = selected&set(card[POS])
                    exposure = ('unlocated' if not selected else 'all' if overlap==selected
                                else 'partial' if overlap else 'none')
                    c[f"{old['category']}_{exposure}"]+=1
                variants[arm]=dict(positions=card[POS],missing=missing,repeat=collisions,mixed=mixed,
                    old_selection_visibility=exposure,token_n=len(ids))
            issues.append(dict(id=sid,split=split,row=i,source=base['public'],old_content=body,
                               refs=ref['ref'],needed=ref['needed'],old_check=check,
                               old_category=old.get('category'),old_code=old.get('code'),
                               old_note=old.get('note'),old_selected=old.get('selected'),arms=variants))
        status[split] = counts
    status['review_only_full_dev'] = checker
    save(out/'rows.jsonl',issues)
    save(out/'tokens.jsonl',token_rows)
    save(out/'missing_train.jsonl',[r for r in issues if r['split']=='train' and r['arms']['first']['missing']])
    save(out/'risks_dev.jsonl',[r for r in issues if r['old_category']=='无依据'])
    write(out/'status.json',status)
    print(json.dumps(status,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--audit-build', type=Path)
    args = p.parse_args()
    if args.audit_build is None:
        build(args.out)
    else:
        audit_panels(args.out,args.audit_build)
