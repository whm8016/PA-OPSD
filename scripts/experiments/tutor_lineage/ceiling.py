"""Offline reference ceiling under one immutable native output per student."""
import itertools,sys
from pathlib import Path
from collections import defaultdict
from ..tutor_repair.task import rows,write,read
def run(out):
    out.mkdir()
    groups=defaultdict(list)
    for p in rows(out.parent/'panel01/dev_pairs.jsonl'):
        groups[p['current']].append(p)
    result={}
    for q,items in groups.items():
        domains=defaultdict(set)
        for t in items:
            for k in ('yes','no'):domains[t[k]].add(t['h'])
        # A non-incident first quote can support no edge and may always be replaced
        # by an incident quote without lowering the objective.
        values=[]
        for slot in itertools.product(*(sorted(v) for v in domains.values())):
            ids=dict(zip(domains,slot))
            values.append((sum(ids[t['yes']]==ids[t['no']]==t['h'] for t in items),ids))
        bound,witness=max(values,key=lambda x:x[0])
        result[q]=dict(records=len(items),upper=bound,assignments=len(values),witness=witness,
                       multiple={i:sorted(w) for i,w in domains.items() if len(w)>1})
    total=sum(x['upper'] for x in result.values())
    write(out/'upper.json',dict(native_only=True,total=total,groups=result))
    print(total,result['3816'])
if __name__=='__main__':run(Path(sys.argv[1]))
