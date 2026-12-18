"""Plain prompt. No optimizer, answer, or preset citation."""
import sys
import engine as e
from task import read,write,rows,digest,facts
def main():
    e.load()
    assert sys.argv[1].startswith('capture')
    data=rows(e.D/'train.jsonl')
    assert len(data)==68 and all(e.op.ids(e.tok,r['public'])==r['prompt'] for r in data)
    for j in range(0,len(data),4):
        g=data[j:j+4]
        assert len({facts(t)[0] for t in g})==1
        assert [t['role'] for t in g]==['source','studentA','studentB','confirm']
    e.infer(data,'initial',limit=192,bs=16)
    e.audit(e.START,True)
    write(e.O/'done.json',dict(steps=0,src=e.WEIGHT,entry=digest(__file__),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':main()
