from .mine import *
def run(o,kind):
    js=jobs()
    d=o.parent/'mine01'
    assert rows(d/'jobs.jsonl')==js and [v['k'] for v in rows(d/'log.jsonl')]==[1,1,1]
    assert kind in ('chrono','shuffle')
    batch(o,[j for j in js if j['kind']==kind],verify,budget=5000,workers=1)
if __name__=='__main__':main(run)
