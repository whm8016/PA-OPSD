"""Mask-preserving local consistency check before the methods or scores are joined."""
from .checks import *
from ..history_retrieval420.live import cc,fields
from ..history_retrieval420.evidence_card import inspect
def run(out):
    b=blind_data()
    p=ROOT/'review01/marks.txt'
    labels=marks(p,b)
    raw=rows(PUBLIC)[420:]
    dump(out/'config.json',dict(mark=sha(p),script=sha(Path(__file__)),n=len(labels),api=0))
    log=[];diff=[]
    for x in b:
        cur,h=cc.unpack(raw[x['i']-1])
        for z in x['replies']:
            if z['label'] not in labels:continue
            a=labels[z['label']]
            pos=[idx for idx,v in enumerate(h,1) if v in [x['stems'][j-1] for j in z['positions']]]
            r=inspect(z['content'],cur,h,pos)
            row=dict(label=z['label'],i=x['i'],code=a['code'],text=z['content'],public=z['positions'],
                evidence=a['evidence'],auto=r,flag=[])
            if r['conflict'] and 'R' not in a['flags']:row['flag'].append('unexpected_conflict')
            if r['outside'] or r['outside_positions']:row['flag'].append('unseen')
            if set(a['flags'])&set('TXU'):row['flag'].append('revisit')
            if not a['history'] and re.search('之前|上次|刚才|做过|掌握|还记得那|你曾经|当时|过去那',z['content']):row['flag'].append('past')
            if 'R' in a['flags'] and len({fields(h)['result'] for h in a['evidence']})!=1:row['flag'].append('ambiguous')
            if row['flag']:diff.append(row)
            log.append(row)
    save(out/'checked.jsonl',log);save(out/'revisit.jsonl',diff)
    dump(out/'status.json',dict(n=len(log),revisit=len(diff),groups=dict(Counter(f for row in diff for f in row['flag']))))
    print('checked',len(log),'revisit',len(diff))
if __name__=='__main__':run(Path(sys.argv[1]))
