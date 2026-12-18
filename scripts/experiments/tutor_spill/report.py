"""Compare each training intervention to the same unmodified seed."""
from .measure import *

def run(out):
    out.mkdir()
    src=BASE/'measure02'
    sources={}
    for k,script in [('measure02','measure'),('move01','move'),('cross01','cross')]:
        folder=BASE/k
        done=read(folder/'done.json')
        assert done['code']==sha(Path(__file__).with_name(script+'.py'))
        assert all(sha(folder/f)==v for f,v in done['files'].items())
        sources[k]=sha(folder/'done.json')
    train=lines(R/'input01/train.jsonl')
    assert len(set(z['q'] for z in train))==len(train)==43
    who=read(src/'eligible.json')
    eligible=np.array([z['eligible'] for z in who]).T
    qs=[z['q'] for z in who]
    assert len(qs)==38 and len(set(qs))==33
    original={(z['seed'],z['name']):relative(np.array(z['delta'])) for z in read(src/'readout.json')}
    def get(tag):
        return np.stack([[original[s,('base' if tag=='base' else str(d)+'_'+tag)][:,d]
                          for d in range(10)] for s in SEEDS])
    ref=get('base')
    contrasts={key:ref-get(key) for key in ('positive','other')}
    for name in ('move','cross'):
        tab={(z['seed'],z['d']):z['rel'] for z in read(BASE/(name+'01/rows.json'))}
        assert len(tab)==50
        contrasts[name]=ref-np.asarray([[tab[s,d] for d in range(10)] for s in SEEDS])
    outputs={}
    for k,z in contrasts.items():
        assert z.shape==(5,10,38) and np.isfinite(z).all()
        signed=diff_ci(z,eligible,qs)
        absolute=diff_ci(abs(z),eligible,qs)
        outputs[k]=dict(signed=signed,absolute=absolute)
        print(k,[(s,round(a['delta'],4),np.round(a['ci'],4).tolist()) for s in ('others','seven') for a in [signed[s]]])
        print('absolute',[(s,round(absolute[s]['delta'],4),np.round(absolute[s]['ci'],4).tolist()) for s in ('others','seven')])
    assert outputs['positive']['signed']==read(src/'summary.json')['main']['relative_exclude']['base_minus_positive']
    for k in ('move','cross'):
        assert outputs[k]['signed']==read(BASE/(k+'01/summary.json'))
        outputs['abs_positive_minus_'+k]=diff_ci(abs(contrasts['positive'])-abs(contrasts[k]),eligible,qs)
    save(out/'summary.json',outputs)
    np.savez(out/'delta.npz',**contrasts,eligible=eligible,seeds=SEEDS)
    save(out/'done.json',dict(code=sha(Path(__file__)),sources=sources,files={f.name:sha(f) for f in out.iterdir()}))

if __name__=='__main__':run(BASE/sys.argv[1])
