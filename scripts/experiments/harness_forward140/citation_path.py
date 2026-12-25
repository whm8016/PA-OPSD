"""Exploratory: trace public retrieval and observed supported references back to named expert problems."""
from .common import *
from .paired_metrics import paired
from collections import Counter
import re,sys
def key(s):
    return re.match(r'^\[(\d+)\]',s)[1]
def trace(x,ref,k):
    a=x['arms'][k];p=ref['panels'];m=a['mark'];e=m['evidence'];doc=a['card']
    gold=set(ref['ref']);refs={key(s) for s in e};shown=[key(s) for s in doc]
    visible=set(shown)&gold
    if k in ('new','old'):
        base=p['v3' if k=='new' else 'oldfull']
        first=p['v3main' if k=='new' else 'oldmain']
        assert a['positions']==base['pos'] and shown==base['q']
        assert a['positions'][:1]==first['pos'][:1] and shown[:1]==first['q'][:1]
    # Strict match relies on one unambiguous adjudicated problem identity and no contrary or uncertain facts.
    ok=bool(a['metrics']['certain'] and len(refs)==1)
    uid=next(iter(refs)) if ok else None
    primary=shown[0] if shown else None
    return dict(gold=sorted(gold),shown=shown,refs=sorted(refs),named=bool(gold),
        primary_match=primary in gold,shown_match=bool(visible),shown_n=len(visible),
        identifying=ok,first_used=ok and primary==uid,
        primary_confirmed=ok and primary==uid and uid in gold,
        named_confirmed=ok and uid in gold,
        backup_confirmed=ok and uid in gold and primary!=uid,
        alternative=ok and uid not in gold and bool(gold))
def run(out,folder):
    ref=NEW.parent/'final_audit01/dev.jsonl';source=folder/'students.jsonl'
    assert sha(source)==read(folder/'status.json')['students']
    dump(out/'config.json',dict(ref=sha(ref),answers=sha(source),source=sha(Path(__file__)),api=0,
             rule='supported and only one identified problem ID, exclude contradictory and uncertain replies'))
    docs=[];students=rows(source)
    for x,r in zip(students,rows(ref),strict=True):
        assert x['i']==r['i'] and x['id']==r['id'] and x['current']==r['current']
        docs.append(dict(i=x['i'],qid=x['qid'],arms={k:trace(x,r,k) for k in x['arms']}))
    assert len(docs)==140 and sum(bool(a['arms']['new']['gold']) for a in docs)==112
    assert sum(len(a['arms']['new']['gold']) for a in docs)==132
    save(out/'per_student.jsonl',docs)
    labels=['primary_match','shown_match','shown_n','identifying','first_used','primary_confirmed','named_confirmed','backup_confirmed','alternative']
    result={}
    for name,cond in [('all',lambda a:True),('named',lambda a:a['new']['named']),
            ('first_gained',lambda a:a['new']['primary_match'] and not a['old']['primary_match']),
            ('first_lost',lambda a:a['old']['primary_match'] and not a['new']['primary_match']),
            ('first_unchanged',lambda a:a['old']['primary_match']==a['new']['primary_match']),
            ('changed_selection',lambda a:a['old']['shown'][:1]!=a['new']['shown'][:1])]:
        sel=[i for i,d in enumerate(docs) if cond(d['arms'])]
        if not sel:continue
        m=paired([students[j] for j in sel],repeats=0)
        result[name]=dict(n=len(sel),indices=[j+1 for j in sel],topics=m['clusters'],
            counts={k:{c:sum(docs[j]['arms'][k][c] for j in sel) for c in labels} for k in docs[0]['arms']},
            shifts={k:m['metrics'][k] for k in ('content','history','risk','certain')})
    assert result['all']['counts']['old']['primary_match']==79 and result['all']['counts']['new']['primary_match']==92
    assert result['all']['counts']['old']['shown_n']==113 and result['all']['counts']['new']['shown_n']==116
    dump(out/'summary.json',result)
    print('checked',len(docs))
if __name__=='__main__':run(Path(sys.argv[1]),ROOT/sys.argv[2])
