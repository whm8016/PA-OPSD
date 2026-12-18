from .study import *
from html import escape
def make(o,stage):
    o.mkdir();b=o.parent;d=b/stage/'result'
    check=read(b/('audit_'+stage)/'passed.json')
    assert digest(d/'effects.jsonl')==check['verified']
    src=b/(stage+'_in');ex=read(src/'math.json');m=read(src/'manifest.json')
    rec=rows(d/'effects.jsonl');by={(x['net'],x['mask']):x for x in rec}
    summaries={}
    for net in NETS:
        for old in [False,True]:
            pairs=[(by[net,j],by[net,j+16]) for j in range(16) if bool(j&2)==old]
            diff=[z['raw']['odds']-x['raw']['odds'] for x,z in pairs]
            dec=[z['proc']['odds']-x['proc']['odds'] for x,z in pairs]
            vals=dict(delta=diff,avg=mean(diff),up=sum(u>0 for u in diff),down=sum(u<0 for u in diff),
                 decoded_up=sum(u>0 for u in dec),decoded_down=sum(u<0 for u in dec),
                 emitted_x_over_10=[sum(x['text'].startswith('x/10') for x in group) for group in zip(*pairs)])
            summaries[net+str(old)]=vals
    write(o/'report.json',dict(by_history=summaries,source=check['verified']))
    html=(HERE/'factor.html').read_text('utf8')
    data=json.dumps([x for x in rec if x['mask']<32],ensure_ascii=False).replace('<',r'\u003c')
    t=next(t for t in panel() if t['i']==108)
    header=''.join('<p>'+escape(v.split('知识点')[0])+'</p>' for v in elements(t) if q(v) in ['3816','3817'])
    assert len(header)>70 and len(m['parts'])==5
    html=html.replace('@ORIGINAL@',header).replace('@ANCHOR@',escape(ex['text'])).replace('@DATA@',data)
    html=html.replace('@NOTES@',''.join('<label><input type="checkbox" value="'+str(1<<j)+'" '+('checked' if j in (1,4) else '')+'><span>'+escape(v)+'</span></label>' for j,v in enumerate(m['parts'])))
    (o/'备课拆分.html').write_text(html,encoding='utf8')
    print(len(rec),summaries['liveTrue'])
if __name__=='__main__':make(Path(sys.argv[1]),sys.argv[2])
