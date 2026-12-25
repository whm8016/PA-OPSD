"""Post-hoc readout and optional, evidence-retaining input adapter. Does not train."""
from .cardmeasure import *
from ..study_cards.content_opsd import messages,ids
from ..clean420.verify import TOK
from transformers import AutoTokenizer
from itertools import permutations
def extend(row,r,sel):
    assert r['id']==row['id']==sel['id']
    c=sel['choices']
    assert list(c['append'][:len(c['old'])])==c['old']
    evidence=[r['past'][j-1] for j in c['append']]
    assert evidence[:len(c['old'])]==r['card']['可引用历史'] and len(evidence)<=4
    assert row['public']==messages(r['now'],dict(prediction=row['prediction'],card=r['card']))
    for j in c['append'][len(c['old']):]:
        u=sel['data'][str(j)]
        assert u['gap']>0 and u['raw'] and (u['cue'] or u['fine'])
        assert fields(r['past'][j-1])['date']<fields(r['now'])['date']
    new=dict(r['card'],可引用历史=evidence)
    return dict(row,public=messages(r['now'],dict(prediction=row['prediction'],card=new)))
def run_all(out):
    pool,rank,res=[D/f for f in sys.argv[2:5]]
    panel=list(rows(pool/'public.jsonl'));selections=list(rows(rank/'selection.jsonl'));scores=list(rows(res/'comparison.jsonl'))
    assert sha(pool/'public.jsonl')==read(rank/'config.json')['pool']
    assert sha(rank/'selection.jsonl')==read(res/'config.json')['selection']
    assert sha(res/'comparison.jsonl')==read(res/'status.json')['comparison']
    review={};manifest={}
    for folder in (rank,D/'extra01',D/'gold01'):
        deck=list(rows(folder/'blinded.jsonl'))
        rel={}
        for line in (folder/'paired_review.txt').read_text(encoding='utf8').splitlines():
            if not line:continue
            label,*nums=line.split()
            for j in map(int,nums):
                assert j not in rel and 1<=j<=len(deck)
                rel[j]=label
        for j,(a,b) in enumerate(deck,1):
            assert pack(a,b) not in review
            review[pack(a,b)]=rel.get(j,'')
        manifest[folder.name]=[sha(folder/t)for t in ('paired_review.txt','blinded.jsonl')]
    dump(out/'config.json',dict(code=sha(Path(__file__)),pairs=manifest,prediction=sha(rank/'selection.jsonl'),scores=sha(res/'comparison.jsonl'),source=sha(SRC/'manifest.json')))
    tok=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True)
    cases=[];info={}
    audit=list(rows(V/'freeze03/audit.jsonl'))
    assert sha(V/'freeze03/audit.jsonl')==read(V/'freeze03/config.json')['audit']
    positions=Counter()
    for split in ['sft420','dev']:
        summary=Counter()
        s0=read(res/'summary.json')[split]
        groups={m:Counter() for m in ['old','balanced','top4','append_all','structural','append']}
        data=[]
        orig=list(rows(SRC/(split+'.jsonl')))
        for r,p,x in zip(panel,selections,scores,strict=True):
            if x['split']!=split:continue
            idx=x['i']-1;item=orig[idx];h=r['past']
            assert item['id']==r['id']==x['id']==p['id']
            ext=extend(item,r,p);data.append(ext)
            if split=='sft420':
                assert item['content']==ext['content']==audit[idx]['v2']
                ref=[t['index']+1 for t in audit[idx]['selected']]
                n=len(r['card']['可引用历史'])
                positions[str(n)+'-'+(str(ref[0]) if len(ref)==1 else 'none' if not ref else 'multi')]+=1
                assert all(t['record'] in r['card']['可引用历史'] for t in audit[idx]['selected'])
            oldtok=len(ids(tok,item['public']));newtok=len(ids(tok,ext['public']))
            assert newtok+len(tok.encode(ext.get('content',''),add_special_tokens=False))+1<=32768
            summary.update(dict(n=1,original_tokens=oldtok,extended_tokens=newtok,delta=newtok-oldtok))
            good={}
            for v in x['prior']:
                t=next(t for t in h if t.startswith('['+v+']'))
                good[v]=review[pack(r['now'],t)]
                summary['gold_link']+=bool(good[v])
                summary['missed_link']+=bool(good[v]) and v in x['missed']
            links={}
            for m,c in groups.items():
                js=p['choices'][m]
                if split=='dev':
                    links[m]=[review[pack(r['now'],h[j-1])]for j in js]
                    c.update(dict(link=sum(bool(v)for v in links[m]),people=any(links[m]),first=bool(links[m] and links[m][0]),gain=any(links[m]) and not any(links['old']),loss=not any(links[m]) and any(links['old'])))
                c['hit_linked_gold']+=sum(bool(label) and num in x['methods'][m]['ids'] for num,label in good.items())
            cases.append(dict(**x,link_review=links,gold_review=good,tokens=[oldtok,newtok]))
        assert len(data)==len(orig)
        lines(out/(split+'_append.jsonl'),data)
        info[split]=dict(stats=summary,groups=groups)
        print(split,dict(summary),{m:dict(c)for m,c in groups.items()})
    print(positions)
    lines(out/'cases.jsonl',cases)
    dump(out/'results.json',dict(info=info,positions=positions))
    # Counterfactual prompts only. Position labels are audit metadata, never part of answer-only SFT.
    sample=[];probe=[]
    for x,r,z in zip(rows(SRC/'sft420.jsonl'),panel,audit):
        card=r['card'];hist=card['可引用历史']
        if len(hist)!=3 or len(z['selected'])!=1:continue
        fact=z['selected'][0]['record']
        for perm in permutations(hist):
            pub=messages(r['now'],dict(prediction=x['prediction'],card=dict(card,可引用历史=list(perm))))
            y=tok.encode(x['content'],add_special_tokens=False)+[tok.eos_token_id]
            assert tok.encode(tok.apply_chat_template(pub+[dict(role='assistant',content=x['content'])],tokenize=False).rstrip('\n'),add_special_tokens=False)==ids(tok,pub)+y
            probe.append(dict(id=x['id'],public=pub))
            sample.append(dict(i=r['i'],slot=perm.index(fact)+1,positions=[hist.index(t)+1 for t in perm],id=x['id']))
    assert len(probe)==129*6
    lines(out/'order_public.jsonl',probe);lines(out/'order_audit.jsonl',sample)
    return dict(n=len(cases),checks=len(sample),api=0,gpu=False,models=0,digests={f.name:sha(f)for f in out.glob('*') if f.name!='log.txt'})
if __name__=='__main__':run(run_all)
