"""Read-back of blinded assessments, with original and new annotations explicitly separated."""
from .analyze import *

def proportions(x):
    z=Counter(t['history'] for t in x)
    return dict(n=len(x),supported=z['S'],unsupported=z['E'],ambiguous=z['U'],no_history=z['N'],
        references=len(x)-z['N'],math_error=sum(t['math']=='E' for t in x),math_unclear=sum(t['math']=='U' for t in x),
        direct=sum(t['direct'] for t in x),either=sum(t['math']=='E' or t['history']=='E' for t in x))
def share(z):
    return [int(z['history']=='E'),int(z['history'] in 'EU'),int(z['history']!='N'),
          int(z['math']=='E'),int(z['math'] in 'EU'),z['direct'],int(z['math']=='E' or z['history']=='E')]
def main(out,stats,blind):
    root=out.parent;dev,g,q,_=inputs()
    cfg=read(root/stats/'verified.json')
    notes=read(root/blind/'verified.json')
    assert sha(root/blind/'reviews.jsonl')==notes['checks']
    assert sha(root/stats/'responses.jsonl')==cfg['response_file']
    reviews={(x['arm'],x['i']):x for x in rows(root/blind/'reviews.jsonl')}
    prior=R/'mathPair01'
    assert sha(prior/'pairs.jsonl')==read(prior/'verified.json')['raw']
    original=[x['first'] for x in rows(prior/'pairs.jsonl')]
    arms=cfg['arms'];joined=[];counts={};pairs={};changes=[]
    byarm={k:[] for k in arms}
    matches={};disagree=[]
    for x in rows(root/stats/'responses.jsonl'):
        k=x['arm'];i=x['i'];r=reviews[k,i];dv=dev[i-1]
        assert dv['id']==r['id']==x['id'] and r['text']==hashlib.sha256(x['text'].encode()).hexdigest()
        current,tail=dv['public'][1]['content'].split('学情记录\n')
        records=json.loads(tail.splitlines()[0])['可引用历史']
        assert len(x['scores'])==6
        z=dict(**x,history=r['history'],math=r['math'],direct=r['direct'],note=r['note'],image='image_' in current,
              has_wrong=any(h.endswith('错误') for h in records),size=len(records))
        joined.append(z);byarm[k].append(z)
        key=(i,r['text'])
        if key in matches:
            prev=matches[key]
            if any(prev[a]!=r[a] for a in ('math','history','direct')):
                disagree.append(dict(i=i,prev=prev,current=r))
        else:matches[key]=r
        if k=='S':
            old=original[i-1]
            assert old['answer']==x['text'] and old['id']==x['id']
            changes.append(dict(i=i,prev_h=old['history'],now_h=r['history'],prev_math='E' if old['E'] else 'U' if old['U'] else 'K',
               now_math=r['math'],prev_direct=int(old['D']),now_direct=r['direct'],prev_note=old['note'],now_note=r['note']))
    assert len(reviews)==len(joined)==140*len(arms)
    for k in arms:
        records=byarm[k];assert [x['i'] for x in records]==list(range(1,141))
        counts[k]=dict(all=proportions(records),image=proportions([t for t in records if t['image']]),
             text=proportions([t for t in records if not t['image']]),wrong_visible=proportions([t for t in records if t['has_wrong']]),
             high=proportions([t for t in records if t['scores'][-1]>=4]))
    heads=['历史无据或矛盾','历史无据或待核','提历史','明确数学问题','数学问题或待核','代答候选','数学或历史问题']
    for pair in cfg['paired']:
        arm,ref=pair.split('-')
        left,right=byarm[arm],byarm[ref]
        a,b=[np.asarray([share(x) for x in z]) for z in (left,right)]
        def calc(j):
            x=compare(a[:,j:j+1],b[:,j:j+1],q,np.ones(140,dtype=bool))
            return dict(change=int((a[:,j]-b[:,j]).sum()),new=x['wins'],gone=x['losses'],rate=x['effect'][0],ci=x['ci'])
        pairs[pair]={key:calc(j) for j,key in enumerate(heads)}
    source_counts=dict(old_error_h=sum(x['prev_h']=='E' for x in changes),new_error_h=sum(x['now_h']=='E' for x in changes),
            old_math_e=sum(x['prev_math']=='E' for x in changes),new_math_e=sum(x['now_math']=='E' for x in changes),
            both_h=sum(x['prev_h']==x['now_h']=='E' for x in changes),both_math=sum(x['prev_math']==x['now_math']=='E' for x in changes),
            old_direct=sum(x['prev_direct'] for x in changes),new_direct=sum(x['now_direct'] for x in changes))
    save(out/'prior_check.jsonl',changes);save(out/'duplicate_disagreements.jsonl',disagree);save(out/'data.jsonl',joined)
    with (out/'首答核验.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['组别','开发行','题号','Content','历史核验','数学核验','代答候选','核验依据','词元数','自然结束','首答'])
        for x in joined:
            w.writerow([x['arm'],x['i'],x['current'],x['scores'][-1],
             dict(E='无据或矛盾',S='有据',N='未引用',U='待核')[x['history']],dict(K='未标错',E='错误',U='待核')[x['math']],x['direct'],x['note'],x['length'],x['eos'],x['text']])
    result=dict(arms=arms,n=len(joined),base_previous=source_counts,counts=counts,paired=pairs,exact_duplicate_rows=len(joined)-len(matches),
            duplicate_conflicts=len(disagree),input_review=notes['checks'],data=sha(out/'data.jsonl'),code=sha(Path(__file__)),api=0)
    dump(out/'verified.json',result)
    print(source_counts,len(disagree),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),*sys.argv[2:])
