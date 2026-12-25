"""Import the delivery alone. Run the same proposals through its original and optional body writers."""
from pathlib import Path
import json,sys,itertools,hashlib
from collections import Counter
def main():
    assert sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and __debug__
    client,release=map(Path,sys.argv[1:])
    sys.path.insert(0,str(client))
    from longtutor_planning import Harness,FocusHarness
    from longtutor_planning.step_writer import GENERAL
    one=Harness(release);two=FocusHarness(release)
    tasks=json.load(sys.stdin)
    stages=Counter()
    cases=tasks['cases']
    expected={(t['q'],t['plan']):[t['prior'],t['body']] for t in tasks['book']}
    examples={};people=[]
    for t in cases:
        args=t['args'];q=args[1];u=t['u'];totals=Counter()
        def add(k):
            totals[k]+=1;stages[k]+=1
        if q not in two._forms:
            assert not t['verified']
            assert not two.prepare(*args).public()
            assert two.respond(*args,'','HCXNF')['shown']==GENERAL
            add('unreviewed')
        else:
            assert t['verified']
            add('reviewed')
            for i in range(4):
                improper=[*args];improper[i]+='w'
                assert two.prepare(*improper).reason=='unsupported'
                add('bad_identity_or_body')
            assert not two.prepare(*args,history=[]).receipt
            add('missing_history')
            for arm in ('own','alias','reverse','none'):
                a=one.prepare(*args,arm=arm);b=two.prepare(*args,arm=arm)
                assert a==b and b.reason=='verified'
                c=b.public()['choices']
                assert [len(v) for v in c]==[3,3,3,4,3]
                cross=two.prepare(*args,arm='none' if arm!='none' else 'own')
                assert two.respond(*args,cross.receipt,'ACXNF',arm=arm)['status']=='unverified'
                for bad in ('','ZZXNF','HCKQF','HCKPF\n',None,3,{}):
                    assert two.respond(*args,b.receipt,bad,arm=arm)['status']=='invalid'
                    add('invalid')
                add('cross_arm')
                for parts in itertools.product(*c):
                    plan=''.join(parts);control=plan[:2]+'XN'+plan[-1]
                    x=one.respond(*args,a.receipt,plan,arm=arm)
                    y=two.respond(*args,b.receipt,plan,arm=arm)
                    assert x['status']==y['status']=='ready',(q,plan,x,y)
                    for k in ('action','gate','reference','relation','route','screen','status'):
                        assert x[k]==y[k]
                    assert [x['body'],y['body']]==expected[q,control]
                    assert x['shown'].endswith(x['body']) and y['shown'].endswith(y['body'])
                    prefix=x['shown'].removesuffix(x['body'])
                    assert prefix==y['shown'].removesuffix(y['body'])
                    if plan[0]=='U':assert not prefix and x==y
                    if plan[0]=='A':assert not y['relation']
                    if plan[1]=='L':assert x==y
                    if y['verified_age']:assert q in ('2822','2999') and plan[:2]=='HL'
                    if y['gate']!='accepted':assert not prefix
                    if arm=='none':assert not prefix
                    add('combinations')
                    add('body_changed' if x['body']!=y['body'] else 'body_preserved')
                    if y['reference']:add('fact')
                    if y['relation']:add('bridge')
                    if y['gate']=='conflict':add('rejected')
                    if arm=='own' and t['split']=='dev' and (control==plan or plan in tasks['requested'][str(u)]):
                        examples[f'{u}_{plan}']=dict(prior=x,current=y,prefix=prefix)
        people.append(dict(u=u,q=q,split=t['split'],counts=totals))
    assert not {'torch','transformers','openai','requests','numpy','tokenizers'}.intersection(sys.modules)
    print(json.dumps(dict(people=people,counts=stages,examples=examples),ensure_ascii=False,allow_nan=False))
if __name__=='__main__':main()
