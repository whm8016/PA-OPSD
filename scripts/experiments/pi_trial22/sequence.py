from .train import *
from collections import Counter
def audit(d,items):
    meta=read(d/'stats.json');out=rows(d/'results.jsonl')
    assert meta['pin']==PIN and meta['updates']==0 and meta['n']==len(items)==len(out)
    results={};base=Counter()
    for x,y in zip(items,out,strict=True):
        assert x['id']==y['id']
        if not x['tests']:
            assert not y['values'];continue
        assert len(y['values'])==7
        q=y['qid']
        record,=[u for u in records(x['contexts']['public']) if u.startswith(q+'\n')]
        assert y['truth']==('对' if record.endswith('正确') else '错')
        t=y['truth'];base[t]+=1
        a=y['values']['public']['pick']==t
        for k,v in y['values'].items():
            assert v['pick']==('对' if v['margin']>0 else '错')
            s=results.setdefault(k,Counter())
            b=v['pick']==t
            s['correct']+=b;s[t]+=b;s['fix']+=not a and b;s['break']+=a and not b
            s['tie']+=v['tie']
    result=dict(total=len(items),counts=base,by_mode=results,updates=0)
    if len(items)==128:assert base=={'对':97,'错':21}
    dump(d.parent/'verified.json',result)
    print(result,flush=True)
def main(root):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    dump(root/'window.json',dict(console=False,flags=subprocess.CREATE_NO_WINDOW))
    while not (F/'status.json').exists():time.sleep(8)
    assert read(F/'status.json')['ok'] and read(O/'probe02_p128/verified.json')['n']==128
    assert sha(F/'data.jsonl')==read(F/'manifest.json')['data']
    for n in [4,128]:
        src=F/f'input{n}.jsonl'
        items=rows(src)
        assert items==rows(F/'data.jsonl')[:n]
        d=gpu.launch(PORT,root.name+f'_rev{n}',{'revision.py':SRC/'revision_gpu.py','data.jsonl':src},
            f'{gpu.PY} -B -u revision.py {gpu.BASE} {gpu.OLD} {REMOTE} {PIN} {CFG}')
        audit(d,items)
    run(root,'CBA','both')
if __name__=='__main__':
    root=O/sys.argv[1]
    try:main(root)
    except BaseException:
        dump(root/'status.json',dict(ok=False));raise
    dump(root/'status.json',dict(ok=True))
    from ..history_retrieval420.live_train import idle
    idle(PORT,root)
