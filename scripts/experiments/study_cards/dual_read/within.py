"""Post hoc paired test, on the originally committed common set of switches."""
from .evaluate import *
def run(out):
    out.mkdir()
    src=BASE/'score01'
    verify(src)
    z=read(src/'paired.jsonl')
    methods={'on_ped':1,'on_math':-1}
    changed=[r for r in z if r['source']['dual']!=r['source']['parent']]
    assert len(changed)==41
    comparison={}
    for key,g in [('all',z),('switch',changed)]:
        assert all(r['scores'][r['source'][k]] is not None for r in g for k in methods)
        comparison[key]=stat(g,methods)
    comparison['disagree']=sum(r['source']['on_ped']!=r['source']['on_math'] for r in changed)
    comparison['veto']=sum(r['source']['on_ped']!=r['source']['dual'] for r in changed)
    save(out/'results.json',comparison)
    save(out/'done.json',dict(code=sha(Path(__file__)),source=sha(src/'done.json'),api=0,hashes={'results.json':sha(out/'results.json')}))
    print(comparison['all']['bounds'][0],comparison['all']['flip_p'])
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
