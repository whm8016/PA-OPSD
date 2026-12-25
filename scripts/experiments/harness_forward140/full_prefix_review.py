"""Sensitivity checks for duplicate attempts, omitted records, and literal wrong-result claims."""
from .common import *
from .checks import RISKS
from ..opd_evolution_research.content_deck import OFF
from collections import Counter
import re,sys
def key(t):return re.match(r'^\[(\d+)\]',t)[1]
def run(out,folder):
    review=ROOT/'review01/prefix_checks.json'
    extra=read(review)
    data=folder/'students.jsonl'
    assert sha(data)==read(folder/'status.json')['students']
    panel=OFF/'official/inputs.jsonl'
    assert sha(panel)==read(ROOT/'lineage01/config.json')['official']
    dump(out/'config.json',dict(input=sha(data),proof=sha(review),entry=sha(Path(__file__)),api=0,prefix=sha(panel)))
    records_out=[];stats={};used=set()
    for x,t in zip(rows(data),rows(panel),strict=True):
        assert x['id']==t['_key']
        hist=t['history_info']
        for k,d in x['arms'].items():
            if k=='retrained':continue
            st=stats.setdefault(k,Counter())
            m=d['mark'];f=set(m['flags'])
            st.update(n=1,history=int(m['history']),risk=int(m['risk']),R=int('R' in f),X=int('X' in f),salutation=int(d['content'].strip().startswith('小同学')))
            if not m['risk']:continue
            row=dict(i=x['i'],label=m['label'],arm=k,code=m['code'],note=m['note'],text=d['content'],evidence=m['evidence'])
            outside=False
            if 'X' in f:
                lab=m['label'];record=extra[lab];used.add(lab)
                matched=record['matched'];reviewed=record['reviewed']
                assert all(0<n<=199 for n in reviewed+matched) and not set(matched)&set(d['positions'])
                assert [key(hist[j-1]) for j in matched]==record['qid']
                row['full_match']=[dict(pos=j,entry=hist[j-1]) for j in matched]
                row['full_review']=[dict(pos=j,entry=hist[j-1]) for j in reviewed]
                row['reason']=record['note']
                st['card_external_supported']+=int(bool(matched))
                st['no_specific_match']+=int(not matched)
                outside=bool(matched) and not (f&(RISKS-{'X'}))
            if 'R' in f:
                e=m['evidence'];qid={key(s) for s in e}
                assert len({s[-2:] for s in e})==1
                row['all_attempts']=[dict(pos=j,entry=s) for j,s in enumerate(hist,1) if key(s) in qid]
                assert row['all_attempts']
                repeated=any(a['entry'][-2:]!=e[0][-2:] for a in row['all_attempts'])
                row['opposite_answer_elsewhere_same_number']=repeated
                st['opposite_answer_elsewhere_same_number']+=int(repeated)
            st['after_crediting_off_card']+=int(not outside)
            records_out.append(row)
    assert used==set(extra),(used,set(extra))
    save(out/'risks.jsonl',records_out);dump(out/'summary.json',stats)
    print('verified',len(records_out))
if __name__=='__main__':run(Path(sys.argv[1]),ROOT/sys.argv[2])
