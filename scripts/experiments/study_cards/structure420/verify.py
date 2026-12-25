"""Separate replay using raw message blocks. Creates a fresh review directory."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime
import sys,re,json,base64,csv,shutil
from build import HERE,SRC,D,META,sha,rows,save,dump,writecsv
def verify(src,dst):
    dst.mkdir(exist_ok=False)
    for f in ('verify.py','view.html'):shutil.copy2(HERE/f,dst/f)
    for f,h in json.loads((src/'input_hashes.json').read_text(encoding='utf8')).items():assert sha(Path(f))==h
    p=src/'teacher_only'
    S=list(rows(p/'train420.jsonl'))
    I={v['q']:v for v in rows(p/'items.jsonl')}
    E={(z['row'],z['old']):z for z in rows(p/'evidence.jsonl')}
    P={(z['old'],z['current']):z for z in rows(p/'pairs.jsonl')}
    M=json.loads((src/'summary.json').read_text(encoding='utf8'))
    assert (len(S),len(I),len(E),len(P))==(420,5103,M['student_pairs'],M['pairs'])
    assert all(len(s['candidate_ids'])==len(set(s['candidate_ids'])) for s in S)
    Q=set();pairs=set();n=Counter();used=set();ev_count=0
    rep=json.loads((src/'audit/image_hashes.json').read_text(encoding='utf8'))
    ids={r['sample_id'] for r in S}
    assert len(ids)==420
    oldstates={r['sample_id']:r for r in rows(D/'states.jsonl') if r['sample_id'] in ids}
    for j,(s,v) in enumerate(zip(S,rows(SRC),strict=True),1):
        assert s['row']==j and s['sample_id']==v['sample_id']
        raw=v['messages'][1]['content'].split('### MEMORY QUERIES')[0]
        blocks=re.findall(r'(?m)^\[(\d+)\]\s*\n(?:(?!^\[\d+\]).)*?^时间: ([\d:.T-]+)\n结果: (正确|错误)',raw,flags=re.S)
        assert len(blocks)==200,(j,len(blocks))
        b,cut,res=blocks.pop()
        assert (b,cut,res)==(s['current'],s['cutoff'],'错误')
        Q.add(b)
        hist=defaultdict(list)
        strict=0
        for pos,(a,t,correct) in enumerate(blocks,1):
            if datetime.fromisoformat(t)>=datetime.fromisoformat(cut):n['time_removed']+=1;continue
            strict+=1
            if a==b:n['same_question_removed']+=1;continue
            hist[a].append(dict(position=pos,time=t,correct=correct=='正确'))
        assert strict==s['prior']==oldstates[s['sample_id']]['prefix_size']
        assert set(s['candidate_ids'])=={a for a in hist if (a,b) in P}
        for a in s['candidate_ids']:
            z=E[j,a];u=P[a,b];used.add((j,a));pairs.add((a,b))
            assert z['evidence']==hist[a] and z['current']==b
            ev_count+=len(hist[a])
            assert all(I[x]['relation'] and I[x]['goal'] and I[x]['step'] for x in [a,b])
            assert u['shared'] and u['delta'] and u['ask']
            if u['can_use']:
                assert I[a]['cluster']!=I[b]['cluster'] and not I[a]['blocked'] and not I[b]['blocked']
                flags={row['correct'] for row in hist[a]}
                typ='positive' if flags=={True} else 'negative' if flags=={False} else 'mixed'
                assert a in s[typ]
                assert z['use']=={'positive':'可作答对类比','negative':'仅作错题对照','mixed':'对错并存'}[typ]
            else:assert z['use']=='暂不引用'
        assert set(s['positive']+s['negative']+s['mixed'])=={a for a in s['candidate_ids'] if P[a,b]['can_use']}
    assert used==set(E) and pairs==set(P) and ev_count==M['events']
    assert len(Q)==112
    n.update(dict(samples=len(S),edges=len(P),student_pairs=len(used),replayed_events=ev_count,focus_images=sum(bool(I[q]['images']) for q in Q)))
    # Opposite outcomes for the very same pair. Never turn an omission into evidence.
    for sample,q,answer in [(45,'770',True),(45,'2189',False),(154,'770',False),(154,'2189',True),
                            (66,'3816',True),(176,'3816',False),(7,'1122',True),(50,'2286',True),
                            (334,'755',True),(334,'754',False),(55,'2420',True),(27,'4118',True)]:
        assert q in S[sample-1]['positive' if answer else 'negative']
    assert I['5812']['blocked'] and I['5812']['status']=='暂停判定'
    assert '4936' in S[41]['mixed']
    assert ('1049','1125') not in P and ('2143','2198') not in P
    assert P['1122','2291']['kind']!=P['2286','2291']['kind']
    assert len({I[q]['q'] for q in Q if I[q]['status']=='本轮核对相符'})==111
    n['old_state_rows']=len(oldstates)
    # Include only the items that occur on a screen. No IDs, labels, keys, privileged answer text.
    keep=Q|{a for a,b in pairs}
    imgs={};small={}
    for q in keep:
        v=I[q]
        small[q]={k:v[k] for k in ('stem','images','options','goal','relation','step','warning','question','status','original_math')}
        for name in v['images']:
            path=META/'images'/(name+'.png')
            assert sha(path)==rep[name]
            imgs[name]='data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
    payload={'I':small,'S':[{k:v for k,v in x.items() if k!='sample_id'} for x in S],
        'P':{a+'-'+b:u for (a,b),u in P.items()},'M':M,'G':imgs,'E':{str(j)+'-'+a:z for (j,a),z in E.items()}}
    bundle=dump(payload).replace('<','\\u003c')
    assert not any(x in bundle for x in ids)
    page=(HERE/'view.html').read_text(encoding='utf8').replace('__BUNDLE__',bundle)
    (dst/'逐题核查.html').write_text(page,encoding='utf8')
    n['embedded_images']=len(imgs)
    save(dst/'verified.json',dict(**n,source=str(src),result='passed',api_calls=0,gpu=False,reviewer='Codex',semantic_validation='single reviewer; no independent teaching labels'))
    print(dump(n))
if __name__=='__main__':verify(Path(sys.argv[1]),Path(sys.argv[2]))
