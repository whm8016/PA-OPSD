"""Use the original upstream Content function only for the missing M2u cohort."""
from .prepare import sha,get,many,Path,sys,save
from ..dk_teacher128.grade import execute,budget,last,deck

def run(path):
    cfg=get(path/'config.json')
    jobs=many(path/'extra.jsonl')
    assert __debug__ and sha(path/'extra.jsonl')==cfg['files']['extra.jsonl']
    assert cfg['ic_cap']==852 and len(jobs)==cfg['additional_content']==140
    assert len({r['id'] for r in jobs})==140
    target=path/'official'
    target.mkdir(exist_ok=True)
    def batches(sc,refs):
        gold={r['_key']:sc._norm_text(r['content']) for r in refs}
        for j in jobs:
            assert j['gold']==gold[j['id']] and deck.bind(sc,j['pred'],j['gold'])==j['key']
        return [('M2u',jobs)]
    execute(target,148,8,batches)
    folder=target/'calls'
    save(target/'state.json',dict(budget=budget(folder),n=len(jobs),valid=sum(bool(last(j,folder).get('scores')) for j in jobs)))

if __name__=='__main__':run(Path(sys.argv[1]))
