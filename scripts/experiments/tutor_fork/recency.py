"""Post-hoc negative controls. No learned detector and no user-visible intervention."""
from .bank import *
from ..tutor_branch import paths
from ..tutor_branch.source import HIST
from ..tutor_transfer.lessons import bounds
from collections import Counter
def run(o):
    o.mkdir();b=o.parent;tok=Tokenizer.from_file(str(TOK))
    mat=rows(b/'temporal01/predictions.jsonl')
    data={(v['i'],v['cycle'],v['tag']):v for v in mat}
    raw=rows(b/'blind01/raw.jsonl')
    d={(v['i'],int(v['arm'][-1])):v for v in raw}
    controls=[]
    for v in mat:
        if v['cycle']<2 or v['tag']!='rolling':continue
        i=v['i'];j=v['cycle']
        pre=d[i,j-1];cur=d[i,j]
        s=data[i,j,'previous']['side'];a=pre['tokens'];z=cur['tokens']
        n=len(commonprefix([a,z]))
        assert pre['first'] and cur['first']
        _,end,_=bounds(tok,dict(content=pre['text'],tokens=a),pre['first'])
        item=dict(i=i,cycle=j,actual=v['actual'],rolling=v['side'],previous=s,
          hit=v['side'] in ('win','lose'),same_first=pre['first']==cur['first'],
          same_start=n>end,body=n-end,n=v['pair']['after'] if v['pair'] else None,
          q=v['q'],available=v['pair'] is not None)
        controls.append(item);add(o/'cases.jsonl',item)
    assert len(controls)==66
    ans={}
    for name,keep in [('previous',lambda v:True),('same_start',lambda v:v['same_start']),
        ('has_pair',lambda v:v['available']),('paired_start',lambda v:v['same_start'] and v['available']),
        ('rolling',lambda v:v['hit'])]:
        xs=[x for x in controls if keep(x)]
        flag=[x for x in xs if x[name if name=='rolling' else 'previous']=='lose']
        z=Counter(x['actual'] for x in flag)
        ans[name]=dict(selected=len(xs),flagged=len(flag),bad=z['bad'],good=z['ok'],unclear=z['unclear'],ids=[[x['cycle'],x['i']] for x in flag])
        print(name,len(xs),len(flag),z)
    hits=[x for x in controls if x['hit']]
    ans['status_concordance']=sum(x['previous']==x['rolling'] for x in hits)
    ans['first_body_token']=sum(x['n']==0 for x in hits)
    print('concordance',ans['status_concordance'],'first',ans['first_body_token'])
    write(o/'results.json',ans)
if __name__=='__main__':run(Path(sys.argv[1]))
