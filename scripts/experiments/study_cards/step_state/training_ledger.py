"""Join all independent first- and second-generation receipts. No GPU access or model selection."""
from .io import read,use,write,lines,sha
from . import ROOT
from collections import Counter
def ranges(seq):
    vals=list(seq)
    return [min(vals),max(vals)]
def run(out,*folders):
    ds=[];g1={};allruns=[];pair={};short=[]
    for f in folders:
        d=read(use(f,'verified.json'))
        assert d['passed'] and not d['api'] and d['teacher']=='fixed base' and d['parameters']==10092544
        seed=d['seed']
        if 'smoke' in d['mode']:
            assert 0<=d['shift_check']<1
            short.append(dict(name=f,seed=seed,arms=list(d['arms']),delta=d['shift_check'],steps=d['steps']))
        else:
            allruns.append((f,d))
            if d['mode']=='fit':
                g1[seed]=d['arms']['live']['end']
                assert len(set(a['start'] for a in d['arms'].values()))==1 and d['paired']['equal_first_step']
                pair[seed]=d['paired']
    assert len(short)==3 and sum(e['steps'] for e in short)==13
    assert set(g1)=={42,314,2026} and len(allruns)==9
    for f,d in allruns:
        seed=d['seed']
        for arm,v in d['arms'].items():
            n=72 if d['mode']=='fit' else 24
            assert v['steps']==n and v['teacher_delta']==0
            if n==24:assert v['start']==g1[seed]
            filename=ROOT/d['source']/'result'/arm/'adapter_model.safetensors'
            assert sha(filename)==v['actual_hash']
            assert v['update']['changed']==392 and v['update']['products']==196
            for loss,g in v['grad'].items():
                assert g['n']==n*12 and g['error']<1.e-6 and min(g['l2'])>0
                assert 0<min(g['direct'])<=max(g['direct'])<=4*n
            ds.append(dict(seed=seed,arm=arm,check=f,run=d['source'],generation=1 if n==72 else 2,
                parameters=d['parameters'],peak=d['peak'],**v))
    assert len(ds)==len(set((z['arm'],z['seed']) for z in ds))==39
    report=dict(arms=len(ds),g1=sum(d['steps'] for d in ds if d['generation']==1),g2=sum(d['steps'] for d in ds if d['generation']==2),
        total=sum(d['steps'] for d in ds),gradient=ranges(v[k] for v in ds for k in ('min_grad','max_grad')),
        delta=ranges(v['update']['product_L2'] for v in ds),adapters=ranges(v['update']['L2'] for v in ds),
        peak=max(v['peak'] for v in ds),max_error=max(g['error'] for v in ds for g in v['grad'].values()),
        teacher=sum(abs(v['teacher_delta']) for v in ds),parents=g1,matched=pair,smoke=short,api=0)
    for key in ('ce','kl'):
        g=[v['grad'][key] for v in ds if key in v['grad']]
        report[key]=dict(token_count=sum(v['n'] for v in g),nonzero=[sum(v['direct'][k] for v in g) for k in range(3)],
                         gradients_per_field=[ranges(v['l2'][k] for v in g) for k in range(3)])
    assert report['total']==1512 and report['g1']==864
    lines(out/'samples.jsonl',ds)
    write(out/'checks.json',report)
    print(report['total'],report['max_error'],report['ce'],report['kl'])
