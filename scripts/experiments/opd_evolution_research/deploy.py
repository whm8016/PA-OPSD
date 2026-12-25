"""The exact visible messages. Teacher-only labels and assessment files stay on the host."""
from .common import *
from .opening import public,arm,ASK
from .conditions import GUARD
from .endpoint import CHOICES
from collections import Counter
import csv
def audited(name):
    d=BASE/'student_state_research/20261218_r1/lock01'
    cfg=read(d/'status.json')
    z=d/name
    assert cfg['status']=='done' and sha(z)==cfg['files'][name]['sha256']
    return z
def controlled(x,which,version):
    c=x['control'][which];a,b=x[version]
    stem,end=b['content'].rsplit('\n',1)
    assert end=='请直接写教学反馈。' and c['system']['content'].startswith(a['content'])
    return [c['system'],dict(b,content=stem+'\n'+c['tail'])]
def prompts(x):
    views=dict(R=x['original'],I=public(x['original']),F=public(x['facts']),H=public(x['harness']))
    terms=arm(views|dict(A=controlled(x,'ask','harness'),B=controlled(x,'hint','harness')))
    aliases={k:('A' if x['choice'][v]=='ask' else 'B') for k,v in [('J','own'),('T','total'),('D','other')]}
    assert all(GUARD not in v['messages'][1]['content'] and len(v['ids'])+224<4096 for v in terms.values())
    assert (terms['F']==terms['H'])==(x['prediction']==x['baseline'])
    return terms,aliases
def run(out,source,split):
    report=read(use(source,'report.json'))
    assert report['sealed_input']==sha(use(source,'public.jsonl'))
    for k,v in report['sources'].items():assert sha(Path(k))==v
    baseline=rows(use(source,'public.jsonl'));assert len(baseline)==140
    pid=audited('people.jsonl');it=audited('bank.jsonl');bank={v['q']:v for v in rows(it)}
    peo=rows(pid)
    assert len(peo)==700==len({x['sample_id'].split('||')[0] for x in peo})
    ids=rows(use(split,'samples.jsonl'))
    selected=set()
    for t in ids:
        if t['role']=='replay_only':continue
        k=peo[t['u']-1]
        assert k['u']<=420 and k['q']==t['q'] and t['id']==k['sample_id']
        selected.update([k['q'],*t['history']])
    old=seal(BASE/'step_state_20261218_r1/inventory01/items.jsonl')
    new=seal(BASE/'step_state_20261218_r1/replica01/items.jsonl')
    orig={x['q']:x for f in [old,new] for x in rows(f)}
    trained={v['q'] for v in peo[:420]}
    lists=rows(BASE/'grounded_opd_bupt_20261215_r1/panel01/inputs/sft420.jsonl')
    seen=set(trained)
    for v in lists:
        part=json.loads(v['public'][1]['content'].split('\n学情记录\n')[1].split('\n预测诊断：')[0])
        seen.update(k.splitlines()[0][1:-1] for k in part['可引用历史'])
    def cols(coll):
        return {(f,orig[q][f]) for q in coll for f in ('q','cluster','template')}
    target={t['q'] for t in baseline}
    assert not target&trained and not cols(selected)&cols(target)
    etrain,eseen=map(cols,(trained,seen))
    inputs=[];index=[]
    check={z:rows(CHOICES/('dev_'+z+'.jsonl')) for z in ('ask','hint')}
    for i,(x,u) in enumerate(zip(baseline,peo[560:],strict=True)):
        q=x['q'];h=bank[q];y=orig[q]
        assert x['idx']==i and x['q']==u['q'] and x['id']==u['sample_id'] and u['u']==x['u']==561+i
        assert x['time']==u['t'] and u['split']=='dev'
        for who in ('ask','hint'):assert controlled(x,who,'original')==check[who][i]['public']
        pts,s=prompts(x);assert h['image']==('image' in y['raw'])
        tags=cols({q})
        row=dict(idx=i,q=q,u=x['u'],k='empty',prefix=[],prompts=pts,aliases=s)
        inputs.append(row)
        index.append(dict(idx=i,u=x['u'],q=q,cluster=y['cluster'],template=y['template'],math=h['math'] if not h['partial'] else None,
              image=h['image'],current_seen=bool(tags&etrain),visible_seen=bool(tags&eseen),visible_id=q in seen,
              routes=s,chars={k:len(v['ids']) for k,v in pts.items()}))
    inputs.sort(key=lambda t:-max(len(v['ids']) for v in t['prompts'].values()))
    assert len(target)==92
    lines(out/'public.jsonl',inputs);lines(out/'samples.jsonl',index)
    # Freeze the inputs before reading the scoring-only bank. No reference material in public.jsonl.
    digest=sha(out/'public.jsonl')
    refs=DATA/'development_checks.psv'
    checks=[dict(r) for r in csv.DictReader(refs.read_text('utf8').splitlines(),delimiter='|')]
    assert len(checks)==len({r['q'] for r in checks})==63 and {r['q'] for r in checks}=={x['q'] for x in index if not x['image']}
    for c in checks:c.update(question=orig[c['q']]['raw'].split('\n知识点:')[0].split('\n',1)[1])
    lines(out/'checks.jsonl',checks)
    assert sha(out/'public.jsonl')==digest
    masks={k:sum(bool(x[k]) for x in index) for k in ['image','math','current_seen','visible_seen','visible_id']}
    cfg=dict(source=source,split=split,n=len(inputs),questions=len(target),masks=masks,teacher_overlap=0,
       max_width=max(max(y['chars'].values()) for y in index),total_public=Counter(k for y in index for k in y['chars']),
       selected={v:sum(y['routes']['J']!=y['routes'][v] for y in index) for v in ['T','D']},
       swapped=sum(x['prompts']['F']!=x['prompts']['H'] for x in inputs),
       batch=16,length=224,penalty=1.,api=0,steps=0,public=digest,
       refs={str(p):sha(p) for p in [refs,it,pid,old,new]},pre=sha(ROOT/'部署读出约定.md'))
    write(out/'info.json',cfg)
    print({k:v for k,v in cfg.items() if k!='refs'})
