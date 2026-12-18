"""Check prior exposure and public prompts + notes against the actual inputs, offline."""
from .prepare import *
from ..tutor_recover.study import encode
from collections import Counter
def check(o):
    o.mkdir();b=o.parent;p=b/'panel01'
    assert all(digest(p/k)==v for k,v in read(p/'receipt.json')['files'].items())
    groups={k:rows(p/(k+'.jsonl')) for k in ['source','gate','fit','reserve']}
    ts=rows(PRE/'panel01/train.jsonl')
    tok=Tokenizer.from_file(str(TOK))
    used=set()
    prior=PRE/'fit01/result'
    for step in (1,2,3):
        path=prior/f'live{step}_examples.json'
        assert digest(path)==read(prior/'done.json')['hashes'][path.name]
        for x in read(path):
            assert x['id']==ts[x['i']-1]['id']
            used.add(x['i'])
    past=exposed([e for t in ts if t['i'] in used for e in elements(t)])
    profiles={}
    for arm,ls in groups.items():
        others=[t for k,g in groups.items() if k!=arm for t in g]
        seen=exposed([e for t in others for e in elements(t)])
        c=Counter()
        for t in ls:
            assert t['id'].split('||')[0] not in {z['id'].split('||')[0] for z in others}
            assert all(not hits(e,seen) for e in elements(t))
            assert t['prompt']==ts[t['i']-1]['prompt']==encode(t,'',tok)['prompt']
            assert all(date(e)<date(elements(t)[0]) for e in elements(t)[1:])
            c.update(dict(n=1,prior_student=t['i'] in used,prior_current=hits(elements(t)[0],past),
                          prior_history=any(hits(e,past) for e in elements(t)[1:])))
        profiles[arm]=dict(c)
    assert not any(profiles[k]['prior_student'] for k in ('fit','gate','reserve'))
    inputs=rows(b/'input01/prompts.jsonl')
    jobs={}
    for a,d in [('off','notes01'),('on','notes02')]:
        rt=b/d
        values={x['k']:x['value']['note'] for x in rows(rt/'answers.jsonl')}
        for x in rows(rt/'jobs.jsonl'):
            if x['arm']==a:jobs[x['k']]=(x,values[x['k']])
    for j,x in enumerate(inputs):
        t=groups['gate'][j//2]
        entry,note=jobs[j]
        old=next(e for e in elements(t)[1:] if q(e)==target(t))
        assert json.loads(entry['messages'][1]['content'])==dict(本题=elements(t)[0],指定旧题=old)
        assert x['public'][1:]==t['public'][1:] and x['prediction']==t['prediction']
        assert x['public'][0]['content'].endswith(note) and x['arm']==entry['arm']==('off','on')[j%2]
        assert x['id']==t['id'] and x['prompt']==encode(x,'',tok)['prompt']
        add(o/'notes.jsonl',dict(i=x['i'],arm=x['arm'],note=note,old=old,current=elements(t)[0],added=len(x['prompt'])-len(t['prompt'])))
    print(profiles)
    write(o/'receipt.json',dict(prior=profiles,prior_n=len(used),n=len(inputs),notes=digest(o/'notes.jsonl'),prompt=digest(b/'input01/prompts.jsonl')))
if __name__=='__main__':check(Path(sys.argv[1]))
