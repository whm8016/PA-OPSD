from .pack import *
def cards2(b):
    assert not any(skillbank(b).values())
    out={};src=jobs()
    for key,name,j in zip(ARMS[2:],['mine01','shuffle01','chrono01'],src,strict=True):
        d=b/name;f=d/'records'/f"{j['k']:05}_1.json"
        v=read(f)
        assert v['stop']=='stop' and v['attempt']==1 and v['k']==j['k']
        original=json.loads(v['content'])
        assert set(original)>=set(KEYS)
        card={}
        for k in KEYS[:3]:
            z=re.split('例如|具体步骤',original[k])[0].strip()
            if z.endswith('，'):z=z[:-1]+'。'
            assert z and not re.search(r'\d|<\|',z)
            card[k]=z
        cases=json.loads(j['messages'][1]['content'])['记录']
        evidence=original['evidence']
        assert len({e['case'] for e in evidence})>=2
        for e in evidence:
            assert e['case']>0 and e['draft']>0
            assert len(e['quote'])>=4 and e['quote'] in cases[e['case']-1]['drafts'][e['draft']-1]['text']
        out[key]=dict(content=card,raw=original,file=f.name,sha=digest(f),kind=key)
    return out
def prompts2(cards):
    rule='\n'+RULE
    out=dict(plain='',principle=rule)
    for k,v in cards.items():
        out[k]=rule+'\n教研笔记（只在适用时参考）\n'+'\n'.join(label+'　'+v['content'][field] for field,label in zip(KEYS[:3],['适用','做法','例外']))
    assert len(set(out.values()))==5
    return out
def prepare(o):
    pack(o,cards2,prompts2)
if __name__=='__main__':prepare(Path(sys.argv[1]))
