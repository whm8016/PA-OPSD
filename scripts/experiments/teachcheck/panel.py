"""Offline proof of common SFT420 drafts and public inputs for the teacher check."""
import json
import re
import sys
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

from ..dk_teacher128 import R as DK, PANEL, BASE, header, qid, card, read, rows, sha, lines, dump
from ..tutor_evolve20.lesson import engine, prompt

O = DK.parent
R = O / 'teachcheck_20261221_r1'
M = O / 'main24_20261221_r1/equal_fit02/payload'
C = O / 'reliable128_20261221_r1/final01'
G = O / 'grounded_opd_bupt_20261215_r1/panel01/train.jsonl'
EQ = O / 'equal420_20261221_r1/fit01/result'
DRAFT = DK/'draft01'
PINS = {
    PANEL:'6b9a8ee41a4de3d38c22afc970d298b7d1864a1c2053e341bdbca14d51c4ae26',
    C/'manifest.json':'6bd94b58ba307cd4d9df61040fb8c86dc883435de390defb9590ede53b94a7de',
    G:'4ec7b738020f786867dfa92bb9bc012454ff8ce0f18560b8af895afdf7aa1009',
    EQ/'rollouts.jsonl':'27ccb9cf837bee62e3dc45f1fe17e7255cfdc235cb578e161aa7dedd84699cac',
    EQ/'generate/responses.jsonl':'d2362a9b11658bdada44967fff13c9475b1a66c9ea69aef325c00c664dc81c37',
    DK/'draft.jsonl':'70b1149810ce4e934501f3d1aa3974691f833c32b729a725280a29e666749eae',
    DK/'dev.jsonl':'5ac382f5906b83d551c0e038fd10d2f3d3c80b30788237a106696a24546c449d',
    DRAFT/'payload/bind.json':'c246eaae9dac8256aa6da8357b167b4f6c380fd50e41ce8b353a4a86e1f7f20a',
    DRAFT/'verified.json':'12cd1651e8755407ed9fef6ac6355aed5fea4734a77ec18d0e3792d923c9cf09',
    DRAFT/'result/done.json':'52e44898b099f3e50ffe8658744adb5813b808a4d14e9a0a8bd448a27fcb1adc',
    M/'fit.jsonl':'645c4b9a78d50ae6cca9cfdd4f2f48fc61f5da7de27174e6734dc516ebf48cd0',
    M/'dev.jsonl':'325f210fd9fd35eb189592753e466ae9b67a938be70678dbae4aae1a9da6c232',
}
STRATEGY = {'Procedural Error':'Stepwise Scaffolding', 'Recall Failure':'Retrieval Practice',
            'Conceptual Gap':'Conceptual Explanation', 'Transfer Deficit':'Analogical Transfer'}


def validate_sources():
    assert __debug__
    assert all(sha(k)==v for k,v in PINS.items())
    bind=read(DRAFT/'payload/bind.json')
    done=read(DRAFT/'result/done.json')
    check=read(DRAFT/'verified.json')
    assert all(sha(DRAFT/'payload'/name)==h for name,h in bind['sha'].items())
    assert bind['parent']==done['teacher']==BASE and done['steps']==check['steps']==0
    assert not done['smoke'] and done['arm']=='draft' and check['n']==128
    assert sha(DRAFT/'result/draft.jsonl')==check['sha']
    assert rows(DRAFT/'result/draft.jsonl')==rows(DK/'draft.jsonl')
    manifest=read(C/'manifest.json')['output']
    for file in ('fit.jsonl','summary.json'):
        assert sha(C/file)==manifest[file]
    gate=read(C/'summary.json')['gate']
    assert gate['material_only'] and gate['pending_flagged_risks']==0
    assert gate['codex_read']==gate['blind1']==gate['blind2']==128
    return gate


def time_of(s):
    return datetime.fromisoformat(s.rsplit('时间: ',1)[1].splitlines()[0])


def public_check(x):
    p=x['public'][1]['content']
    assert p.endswith(f"\n预测诊断：{x['prediction']}\n教学策略：{STRATEGY[x['prediction']]}\n请直接写教学反馈。")
    assert '教师备课' not in p and '教学示范' not in p
    assert header(x).endswith('结果: 错误')
    hist=card(x)['可引用历史']
    assert all(time_of(s)<time_of(header(x)) and s.endswith(('结果: 正确','结果: 错误')) for s in hist)
    return [s.splitlines()[0].strip('[]') for s in hist]


def extra(x):
    p,t=x['public'],x['teacher']
    assert t[0]==p[0] and p[1]['role']==t[1]['role']=='user'
    assert t[1]['content'].startswith(p[1]['content']+'\n教师备课（不照抄）\n')
    return t[1]['content'][len(p[1]['content']):]


def verified_draft(x,d):
    assert x['id']==d['id'] and x['prediction']==d['prediction']
    assert prompt(x['public'])==d['prompt']
    tokens=d['tokens']
    assert 0<len(tokens)<=192 and not {151643,151645}.intersection(tokens[:-1])
    assert tokens[-1]==151645 or len(tokens)==192
    assert engine().decode(tokens)==d['content'] and d['content'].strip()


def build():
    gate=validate_sources()
    fit=rows(C/'fit.jsonl')
    dev=rows(M/'dev.jsonl')
    pool=rows(G)
    drafts=rows(DK/'draft.jsonl')
    ids=lambda data:[x['id'] for x in data]
    people=lambda data:set(x['id'].split('||')[0] for x in data)
    topics=lambda data:set(map(qid,data))
    split=read(PANEL)
    assert ids(fit)==split['fit'] and ids(dev)==split['dev']
    assert set(ids(fit))<=set(ids(pool))
    for data,n,k in [(fit,128,57),(pool,420,112),(dev,140,92)]:
        assert len(data)==len(people(data))==n and len(topics(data))==k
    assert not people(pool)&people(dev) and not topics(pool)&topics(dev)
    orig={x['id']:x for x in pool}
    rollout={x['id']:r for x,r in zip(pool,rows(EQ/'rollouts.jsonl'),strict=True) if x['id']==r['id']}
    assert len(rollout)==420
    changed_dev=[]
    for i,(x,r,y) in enumerate(zip(dev,rows(EQ/'generate/responses.jsonl'),rows(DK/'dev.jsonl'),strict=True)):
        public_check(x)
        assert set(x)=={'id','prediction','public'}
        assert x['id']==r['id']==y['id'] and x['prediction']==r['prediction']==y['prediction']
        assert prompt(x['public'])==r['prompt']
        if x['public']!=y['public']:
            changed_dev.append(i+1)
    assert changed_dev==[46,136]
    probes,changes,visible,used=[],[],[],[]
    for i,(x,b,d,y) in enumerate(zip(fit,rows(M/'fit.jsonl'),drafts,rows(DRAFT/'payload/fit.jsonl'),strict=True)):
        z=orig[x['id']]
        r=rollout[x['id']]
        assert x['id']==b['id']==y['id'] and x['public']==b['public']==y['public']
        assert x['prediction']==b['prediction']==y['prediction']==z['prediction']
        assert x['content'].strip() and extra(b)==extra(z)
        assert prompt(z['public'])==r['prompt'] and prompt(z['teacher'])==r['teacher']
        verified_draft(x,d)
        hist=public_check(x)
        refs=re.findall(r'\[(\d+)\]',extra(x))
        assert set(refs)<=set(hist)
        visible.extend(hist)
        used.extend(refs)
        if b['public']!=z['public']:
            old,new=card(z),card(b)
            delta=[s for s in old['可引用历史'] if s not in new['可引用历史']]
            assert header(z)==header(b) and len(delta)==1 and delta[0].startswith('[448]\n')
            assert time_of(delta[0])<time_of(header(x)) and delta[0].endswith('结果: 错误')
            old['可引用历史'].remove(delta[0])
            assert old==new
            changes.append(dict(row=i+1,id=x['id'],old420=z['public'],aligned=x['public'],omitted=delta))
        probes.append(dict(i=i,id=x['id'],qid=qid(x),prediction=x['prediction'],public=x['public'],
                           old_teacher=b['teacher'],teacher=x['teacher'],prompt=d['prompt'],
                           old_teacher_tokens=prompt(b['teacher']),teacher_tokens=prompt(x['teacher']),
                           tokens=d['tokens'],response=d['content']))
    assert [x['row'] for x in changes]==[43]
    assert all(len(x[k])+192<=32768 for x in probes for k in ('prompt','teacher_tokens','old_teacher_tokens'))
    def exposure(questions):
        overlap=set(questions)&topics(dev)
        return dict(events=len(questions),unique=len(set(questions)),dev_topics=sorted(overlap),
                    dev_people=sum(qid(x) in overlap for x in dev))
    summary=dict(parent=BASE,train_pool=420,fit=128,fit_questions=57,dev=140,dev_questions=92,
                 pool_dev_person_overlap=0,pool_dev_current_topic_overlap=0,visible=exposure(visible),
                 teacher_C_explicit_ids=exposure(used),public_aligned_to_draft=128,old_notes_equal_to_420=128,
                 B_full_equal_to_420=127,B_public_realigned=[43],dev_changed_from_DK=changed_dev,
                 dev_prompt_equal_to_420=140,strictly_earlier_visible_events=True,material_gate=gate,
                 cached_SFT420=dict(batch=12,greedy=True,budget=192,
                    cap=sum(len(d['tokens'])==192 for d in drafts),
                    eos=sum(d['tokens'][-1]==151645 for d in drafts)),
                 A='public',B='old_teacher (historical diagnostic only)',C='teacher (reviewed final01)',
                 script=sha(__file__),inputs={k.as_posix():v for k,v in PINS.items()},
                 api=0,updates=0,new_forward=0,sealed=False)
    return probes,changes,summary


def main(tag):
    assert __debug__ and re.fullmatch(r'panel\d+',tag)
    dest=R/tag
    dest.mkdir(parents=True,exist_ok=False)
    try:
        probes,changes,summary=build()
        lines(dest/'probe.jsonl',probes)
        lines(dest/'alignment.jsonl',changes)
        for src in (C/'fit.jsonl',M/'dev.jsonl'):
            (dest/src.name).write_bytes(src.read_bytes())
            assert sha(dest/src.name)==sha(src)
        assert rows(dest/'probe.jsonl')==probes
        summary['files']={p.name:sha(p) for p in dest.glob('*.jsonl')}
        dump(dest/'verified.json',summary)
        print(json.dumps(summary,ensure_ascii=False))
    except Exception:
        (dest/'failure.log').write_text(traceback.format_exc(),encoding='utf8')
        raise


if __name__=='__main__':
    main(sys.argv[1])
