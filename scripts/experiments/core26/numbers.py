"""Follow old question numbers from the actual messages into sampled sequences and deployment."""
from . import *
from .plan import DATA,verify,SPECS
from .execute import attest
from collections import Counter
import sys,re,statistics
DIGITS=re.compile(r'[\[【]\s*([0-9]+)\s*[\]】]')
EXTRA=re.compile(r'第\s*([0-9]+)\s*题|［\s*([0-9]+)\s*］')

def fields(item,text):
    curr=qid(item)
    old={s.splitlines()[0].strip('[]') for s in card(item)['可引用历史']}
    hits=set(DIGITS.findall(text))
    called=hits-{curr}
    other={a or b for a,b in EXTRA.findall(text)}
    return dict(brackets=sorted(hits),old=sorted(called),in_card=sorted(called&old),
           outside=sorted(called-old),current=curr in hits,other=sorted(other),any_style=bool(hits|other))

def taken(tokens,gradient,text,tok):
    """Recover digit offsets in the actual sampled sequence, even when retokenization differs."""
    assert tok.decode(tokens,skip_special_tokens=True)==text
    assert len(tokens)==len(gradient)
    if not DIGITS.search(text):return []
    # Decode true prefixes, never reconstruct the sequence by encoding the displayed answer.
    pieces=[tok.decode(tokens[:j],skip_special_tokens=True) for j in range(len(tokens)+1)]
    output=[]
    for m in DIGITS.finditer(text):
        group=[]
        for position in range(*m.span(1)):
            # Require that the printable prefix including this digit agrees character-for-character.
            word=text[:position+1]
            found=next((i for i,p in enumerate(pieces) if p.startswith(word)),None)
            assert found and not pieces[found-1].startswith(word)
            group.append(found-1)
        idx=sorted(set(group))
        output.append(dict(digits=m[1],position=idx,norm=[gradient[j] for j in idx]))
    return output

def run(tag,*names):
    plan=verify()
    d=R/tag;d.mkdir()
    tok=engine()
    dev=rows(DATA/'dev.jsonl');fit=rows(DATA/'fit.jsonl')
    groups={};detail=[];deploy=[];files={}
    for name in names:
        job=R/name;c=attest(job);arm=c['arm']
        assert c['dev']==140 and not c['short'] and arm not in groups
        files[name]=sha(job/'verified.json')
        rate=Counter()
        for i,(v,p) in enumerate(zip(dev,rows(job/'result/responses.jsonl'),strict=True),1):
            assert v['id']==p['id']
            rec=fields(v,p['content'])
            deploy.append(dict(i=i,arm=arm,q=qid(v),**rec))
            for z,f in rec.items():rate['deploy_'+z]+=int(bool(f))
        if c['steps']:
            for i,(v,p) in enumerate(zip(fit,rows(job/'result/rollouts.jsonl'),strict=True),1):
                assert v['id']==p['id'] and p['prompt']==prompt(v['public'])
                boundary=len(p['keep'])-sum(p['keep'])
                targ=fields(v,tok.decode(p['gold'][boundary:],skip_special_tokens=True))
                assert not targ['any_style']
                prefix=fields(v,tok.decode(p['gold'][:boundary],skip_special_tokens=True))
                assert not any(p['ce_gradient'][:boundary])
                obs=fields(v,p['response'] or '')
                signal=taken(p['tokens'],p['kl_gradient'],p['response'],tok) if p['tokens'] else []
                rate['ce_prefix']+=int(prefix['any_style'])
                rate['joint']+=int(bool(p['tokens']))
                for key in ('old','outside','current','any_style','other'):
                    rate['rollout_'+key]+=int(bool(obs[key]))
                rate['digit_positions']+=sum(len(x['position']) for x in signal)
                rate['digit_positions_nonzero']+=sum(sum(n>0 for n in x['norm']) for x in signal)
                detail.append(dict(i=i,arm=arm,q=qid(v),prefix=prefix,online=obs,positions=signal))
        groups[arm]=dict(rate)
    lines(d/'training.jsonl',detail);lines(d/'deployment.jsonl',deploy)
    if set(groups)==set(SPECS):
        assert len(detail)==768 and len(deploy)==1120
    dump(d/'verified.json',dict(plan=sha(R/'plan.json'),code=sha(__file__),inputs=files,
         summary=groups,api=0,training=sha(d/'training.jsonl'),deployment=sha(d/'deployment.jsonl')))
    print(groups)
if __name__=='__main__':run(*sys.argv[1:])
