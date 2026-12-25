"""Pre-flight the exact three seed permutations, split boundary and pinned sources."""
from .training import *
def run(out):
    # Import the decorated functions, too. Compilation alone misses unbound decorators.
    from . import train_equation as worker
    assert callable(worker.causal_check) and callable(worker.main)
    code=train_files()
    for k,v in code.items():compile(v.read_text('utf8'),k,'exec')
    assert '"equation-review"' in code['v3.py'].read_text('utf8')
    assert "with torch.no_grad(), model.disable_adapter()" in code['v3.py'].read_text('utf8')
    tok=Tokenizer.from_file(str(TOK))
    cases=[]
    spec,small=plan(42,'update_smoke')
    for seed in SEEDS:
        spec,tasks=plan(seed,'first')
        if seed==42:assert tasks[:len(small)]==small
        blocked=rows(use(spec['panel'],'ext.jsonl'))+rows(use(spec['panel'],'screen.jsonl'))
        for k in ['u','cluster','q']:
            assert not {t[k] for t in tasks}&{t[k] for t in blocked}
        for j,t in enumerate(tasks):
            assert tok.decode(t['gold'],skip_special_tokens=True)
            n=len(t['head']['M'])+len(t['suffix'])+len(t['draft'])+1+36
            assert n<960
            cases.append(dict(trial=seed,step=j//4+1,i=t['i'],n=n,draft=tok.decode(t['draft']),
                    ref=tok.decode(t['gold']),size=len(t['gold'])))
    lines(out/'samples.jsonl',cases)
    v=dict(seeds=SEEDS,src={k:sha(f) for k,f in code.items()},n=len(cases),
        width=max(t['n'] for t in cases),short=8,overlap=0,plan=spec['training'],api=0)
    write(out/'verified.json',v)
    print(v)
