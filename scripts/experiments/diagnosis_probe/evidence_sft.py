"""Matched SFT interventions that generate a checkable reason before diagnosis."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.gold_evidence_first import data


def visible(row):
    user = row['messages'][1]['content']
    history, current = user.removeprefix('### INTERACTION HISTORY\n').split('\n\n### CURRENT QUESTION\n')
    current, _ = current.split('\n\n### MEMORY QUERIES\n')
    records = re.split(r'\n\n(?=\[\d+\]\n)', history) if history else []
    if len(records) > 200 or any(not fields(text)['qid'] for text in records):
        raise ValueError('Unrecognized visible history')
    return records, current


def reasons(history, question):
    current = fields(question)
    tag = current['concepts'][-1] if current['concepts'] else None
    control = f"当前题[{current['qid']}]所列末项知识点为{tag or '未记录'}，本次结果为{current['result'] or '未记录'}。"
    candidates = []
    for pos, text in enumerate(history):
        item = fields(text)
        if (tag and tag in item['concepts'] and item['date'] and current['date']
                and item['date'] < current['date'] and item['result'] in ('正确', '错误')):
            candidates.append((item['date'], pos, item))
    selected = sorted(candidates)[-2:]
    evidence = '可见历史中没有带明确正误且严格早于当前作答的末项知识点匹配记录。'
    if selected:
        observations = '、'.join(f"[{r['qid']}]（{t.isoformat()}）{r['result']}" for t, _, r in selected)
        evidence = f'知识点“{tag}”在此前的可见记录中有{observations}。'
    return {'current': control, 'history': evidence}, [pos for _, pos, _ in selected]


def prepare(source, output):
    manifest = data.verify(source)
    output.mkdir(parents=True, exist_ok=False)
    inputs = data.read_jsonl(source / 'sft_memory_first.jsonl')
    arms = {'current': [], 'history': []}
    audit = []
    for row in inputs:
        old = data.assistant_target(row)
        history, question = visible(row)
        reasons_by_arm, positions = reasons(history, question)
        for arm, reason in reasons_by_arm.items():
            revised = {key: reason if key == 'reason' else old[key]
                       for key in ('memory', 'reason', 'diagnosis', 'strategy', 'content')}
            message = {'role': 'assistant', 'content': json.dumps(revised, ensure_ascii=False)}
            arms[arm].append({**row, 'messages': [*row['messages'][:2], message]})
        audit.append({'sample_id': row['sample_id'], 'label': old['diagnosis'], 'positions_0_based': positions,
                      'records': [history[p] for p in positions], **reasons_by_arm})
    for arm, rows in arms.items():
        data.write_rows(output / f'{arm}.jsonl', rows)
    data.write_rows(output / 'citations.jsonl', audit)
    coverage = {label: dict(Counter(len(item['records']) for item in audit if item['label'] == label))
                for label in manifest['counts']['sft']}
    data.write_json(output / 'manifest.json', {'source_manifest': data.digest(source / 'manifest.json'),
                    'ids': manifest['ids']['sft'], 'coverage': coverage, 'files': {
                    f'{name}.jsonl': data.digest(output / f'{name}.jsonl') for name in (*arms, 'citations')}})


def train(bundle, arm, output, model, pin, smoke):
    from transformers import set_seed

    from scripts import train_pa_opsd_sft as sft
    from scripts.experiments.gold_evidence_first import run
    from scripts.run_pa_opsd_gold import check_update, verify_base

    manifest = data.read_json(bundle / 'manifest.json')
    path = bundle / f'{arm}.jsonl'
    if data.digest(path) != manifest['files'][path.name]:
        raise ValueError('Training input digest mismatch')
    rows = data.read_jsonl(path)
    if len(rows) != 420 or [r['sample_id'] for r in rows] != manifest['ids']:
        raise ValueError('Unexpected training cohort')
    verify_base(model, pin)
    output.mkdir(parents=True, exist_ok=False)
    if smoke:
        rows = run.longest_prompts(rows, str(model), 4)
        path = output / 'smoke.jsonl'
        data.write_rows(path, rows)
    steps = len(rows) // 4
    config = SimpleNamespace(accumulation=4, arm='memory_first', model=str(model))
    argv = run.train_args(config, path, steps, 2e-5, None, output)
    receipt = {'arm': arm, 'smoke': smoke, 'argv': argv, 'data_sha256': data.digest(path),
               'manifest_sha256': data.digest(bundle / 'manifest.json'), 'base_pin_sha256': data.digest(pin),
               'runner_sha256': data.digest(Path(__file__)), 'seed': run.SEED, 'rows': len(rows)}
    data.write_json(output / 'run_config.json', receipt)

    def checked(actual, _):
        if actual != rows:
            raise ValueError('Training cohort changed')

    set_seed(run.SEED)
    if sft.main(argv, validate_manifest=checked):
        raise RuntimeError('Training failed')
    check_update(output)
    summary = data.read_json(output / 'training_summary.json')
    if summary['optimizer_steps'] != steps or summary['data_sha256'] != receipt['data_sha256']:
        raise ValueError('Incomplete training or input mismatch')
    data.write_json(output / 'run_receipt.json', {**receipt, 'effective_steps': steps,
                    'loss_tokens': summary['supervised_tokens_seen'], 'adapter': run.adapter_identity(output)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    prep = subs.add_parser('prepare')
    prep.add_argument('source', type=Path)
    prep.add_argument('output', type=Path)
    fit = subs.add_parser('train')
    for arg in ('bundle', 'output', 'model', 'pin'):
        fit.add_argument(arg, type=Path)
    fit.add_argument('arm', choices=('current', 'history'))
    fit.add_argument('--smoke', action='store_true')
    args = vars(parser.parse_args())
    command = args.pop('command')
    (prepare if command == 'prepare' else train)(**args)
