"""Only standard library. Run from a clean interpreter with site packages disabled."""
import sys,json,itertools,hashlib,os
from collections import Counter
from pathlib import Path

def main():
    assert __debug__ and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
    base,release=map(Path,sys.argv[1:])
    sys.path.insert(0,str(base))
    from longtutor_planning import Harness
    engine=Harness(release)
    args=json.load(sys.stdin)
    cases=args['cases']
    count=Counter()
    from longtutor_planning.compose_live import screened
    for t in args['age']:
        form=engine._forms[t['q']];plan=t['plan'];s=t['wording']
        assert screened(form,plan,s)==('keep',True)
        count['age_allowed']+=1
        for f,p,v in [(form,plan,s+'你过去就会。'),(form,plan,s+'！'),
                      (form,'A'+plan[1:],s),(engine._forms['2287'],plan,s)]:
            assert screened(f,p,v)==('historical_or_personal',False)
            count['age_blocked']+=1
    for t in cases:
        sample=t['args'];u=t['u'];q=t['q'];body=sample[-1];history=t['history']
        req=engine.prepare(*sample)
        if not t['verified']:
            assert not req.public() and not req.receipt
            assert engine.respond(*sample,'','HCKPF')['status']=='unverified'
            count['unenrolled']+=1
            continue
        assert req.reason=='verified' and req.receipt
        assert req==engine.prepare(*sample,history=history)
        count['verified']+=1
        def reject(p):
            assert not p.receipt and p.public()=={} and p.reason=='unsupported'
            count['guarded']+=1
        for k in range(4):
            tmp=list(sample);tmp[k]+='0' if k!=2 else '.000019'
            reject(engine.prepare(*tmp))
        reject(engine.prepare(*sample,history=history[:-1]))
        reject(engine.prepare(*sample,history=[dict(history[0],correct=1-history[0]['correct'])]+history[1:]))
        reject(engine.prepare(*sample,history=[dict(history[0],sample_id='_')]+history[1:]))
        for arm in ('own','reverse','alias','none'):
            rq=engine.prepare(*sample,arm=arm);v=rq.public()
            assert set(v)=={'statistics','cards','current','available','choices','support_batches','text_only','image_flag'}
            assert sample[0] not in json.dumps(v,ensure_ascii=False) and sample[2] not in json.dumps(v,ensure_ascii=False)
            assert v['statistics']==t['stats']
            o=t['offers'][arm]
            assert v['cards']==o['cards'] and v['choices']==o['choices']
            for card in v['cards']:assert set(card)=={'code','relation','outcome'}
            def emit(p,tag=rq.receipt):return engine.respond(*sample,tag,p,arm=arm)
            assert emit('HCKPF',rq.receipt+'?')['status']=='unverified'
            assert emit('HCKPF',engine.prepare(*sample,arm='none' if arm!='none' else 'own').receipt)['status']=='unverified'
            other=next(y for y in cases if y['verified'] and y['u']!=u)
            assert emit('HCKPF',engine.prepare(*other['args'],arm=arm).receipt)['status']=='unverified'
            for bad in ['',None,23,{},'ACKPX','XCKPS','HCKPF\n']:
                assert emit(bad)['status']=='invalid' and not emit(bad)['reference']
            count['invalid_proposals']+=7;count['invalid_receipts']+=3
            cols={c['code']:c for c in v['cards']}
            outputs={}
            choices=['ACXNF','HCXNF','UCXNF']
            for h,c,p in itertools.product('AHU',v['choices'][2],'PRBN'):choices.append(h+'C'+c+p+'F')
            for key in dict.fromkeys(choices):
                c=key[2];h=key[0];p=key[3];r=emit(key)
                card=cols.get(c)
                ok=card is not None and p in ['B',('P' if card['outcome']=='对' else 'R')]
                assert (r['gate']=='accepted')==ok
                assert r['body']==t['w'][h]
                guard=t['screen'][h]
                if guard!='keep':
                    assert q in ['2822','2999'] and h=='H' and r['verified_age']
                    count['verified_age']+=1
                else:assert not r['verified_age']
                assert r['screen']=='keep' and r['status']=='ready'
                include=ok and p!='B' and h!='U'
                link=ok and h=='H'
                assert include==r['reference'] and link==r['relation']
                fact=o['truth'][c] if include else ''
                bridge=card['relation'] if link else ''
                assert r['shown']==fact+bridge+t['w'][h]
                if include:count['positive_facts' if p=='P' else 'negative_facts']+=1
                if not ok:assert '[' not in r['shown']
                count['outputs']+=1
            count['arms']+=1
    assert not {'torch','transformers','openai','requests','numpy','tokenizers'}.intersection(sys.modules)
    print(json.dumps(count))
if __name__=='__main__':main()
