"""Offline paired decomposition. The early union is descriptive, not a deployment policy."""
from .study import panel24, read, rows, write, digest, Path, sys

def transitions(items):
    by={(x['i'],x['name']):x for x in items}
    pupils={i for i,k in by}
    groups=sorted({k for i,k in by})
    assert len(items)==len(by)==len(pupils)*len(groups)
    assert all(not x['target'] or x['ok'] for x in items)
    success={k:{i for i in pupils if by[i,k]['target']} for k in groups}
    early=success['live1_plain']|success['live2_plain']
    late=success['live3_plain']
    lost=early-late
    strict={i for i in lost if by[i,'live3_plain']['ok'] and not by[i,'live3_plain']['use']}
    cohort=dict(early_union=early,lost=lost,strict_lost=strict,retained=early&late,
                acquired=late-early,never=pupils-early-late)
    arms={}
    for k,seen in success.items():
        if not k.startswith('live3_'):continue
        fields=dict(target=seen,restored=seen&lost,strict_restored=seen&strict,
                    novel=seen-early-late,regressed=late-seen,kept=seen&late)
        assert len(seen)==len(late)+len(fields['restored'])+len(fields['novel'])-len(fields['regressed'])
        arms[k]={f:sorted(s) for f,s in fields.items()}
    return dict(n=len(pupils),groups={f:sorted(s) for f,s in cohort.items()},arms=arms)

def run(o,src):
    d=o.parent/src
    assert digest(d/'full.jsonl')==read(d/'summary.json')['sha']
    items=rows(d/'full.jsonl')
    assert len(items)==168 and {t['i'] for t in panel24()}=={x['i'] for x in items}
    r=transitions(items)
    o.mkdir()
    write(o/'pairs.json',dict(input=digest(d/'full.jsonl'),**r))
    print(r['groups'])
    for k,v in r['arms'].items():print(k,v)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
