"""Export a reusable text inventory separate from the immutable training receipts."""
from . import *
from .plan import verify,DATA,AUD
import re,sys,hashlib
from collections import Counter

def cleaned(s):
    # Removing [1935] from "类似的[1935]题" previously duplicated the classifier.
    s=s.replace('数回题题','数回题')
    assert s.strip() and not re.search(r'题题|道道题|题号|[【\[]\s*\d+\s*[\]】]|第\s*\d+\s*题|image_|<\|',s),s
    return s

def export(tag):
    plan=verify()
    d=R/tag;d.mkdir();out=[];changes=[]
    for x,y,z in zip(rows(DATA/'fit.jsonl'),rows(DATA/'ledger.jsonl'),rows(AUD/'audit.jsonl'),strict=True):
        i=y['i']
        assert i==len(out)==x['i']==z['i']
        assert x['id']==y['id']==z['id']==plan['fit'][i]
        assert x['full']==encode(y['text'])+[EOS] and bool(y['first'])==bool(x['corr'])
        demo=cleaned(y['text'])
        if demo!=y['text']:
            assert i==19 and x['kind']=='X' and x['q']=='1530'
            assert any(h.startswith('[1935]') and '数回题' in h and h.endswith('正确') for h in card(x)['可引用历史'])
            changes.append(dict(i=i,old=y['text'],text=demo,old_tokens=len(x['full']),tokens=len(encode(demo))+1))
        fix=z['correction']
        if fix:
            assert cleaned(y['first'])==y['first']==fix['first']
            assert x['corr']['gold']==fix['prefix']+encode(y['first'])
            assert x['corr']['keep']==[0]*len(fix['prefix'])+[1]*len(encode(y['first']))
            assert x['extra']==y['variant'] and y['variant'].endswith(fix['fact'])
            target=dict(old_prefix=fix['pre'],old_prefix_tokens=fix['prefix'],replace=fix['negative'],
                correction=y['first'],teacher_only=y['variant'],reason=z['first_review'])
        else:
            target=None
            assert not x['extra'] and not y['variant']
        out.append(dict(row=i+1,i=i,id=x['id'],q=x['q'],kind=x['kind'],source=y['origin'],
            demo=demo,training_text=y['text'],full_original=demo==z['raw_demo'],changed=demo!=y['text'],
            public=x['public'],teacher=x['teacher'],first=target,
            teacher_feedback_only=bool(target),reason=z['review']))
    assert [x['i'] for x in changes]==[19] and len(out)==128 and sum(x['first'] is not None for x in out)==29
    lines(d/'materials.jsonl',out)
    v=dict(people=len(out),updates=0,api=0,changes=changes,active=29,fallback=99,
        full_source=dict(Counter(x['source'] for x in out)),literal_first=sum(x['full_original'] for x in out),
        file=sha(d/'materials.jsonl'),script=sha(__file__),training=sha(DATA/'fit.jsonl'),plan=sha(R/'plan.json'))
    dump(d/'verified.json',v)
    print('inventory',v['people'],v['active'],v['literal_first'],[x['i'] for x in changes])
if __name__=='__main__':export(sys.argv[1])
