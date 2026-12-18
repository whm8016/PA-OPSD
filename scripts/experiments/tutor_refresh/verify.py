"""Second pass from raw generations without the scoring module."""
from .plan import *
from html.parser import HTMLParser
from collections import Counter
import math,ast
class HTML(HTMLParser):
    def __init__(self):
        super().__init__();self.in_article=False;self.current=None;self.docs=[];self.ids=[];self.refs=[]
    def handle_starttag(self,tag,attrs):
        p=dict(attrs)
        if 'id' in p:self.ids.append(p['id'])
        if 'href' in p:self.refs.append(p['href'].removeprefix('#'))
        if tag=='article':self.in_article=True
        elif self.in_article and tag=='p':self.current=''
    def handle_data(self,data):
        if self.current is not None:self.current+=data
    def handle_endtag(self,tag):
        if tag=='p' and self.in_article:
            self.docs.append(self.current);self.current=None
        if tag=='article':self.in_article=False
def run(o):
    b=o.parent;o.mkdir()
    primary=b/'score01';sc=read(primary/'results.json');d=b/'fit01/result'
    view=b/'view01/逐人核对.html'
    assert digest(view)==read(b/'view01/receipt.json')['sha']
    html=HTML();html.feed(view.read_text('utf8'))
    assert len(html.ids)==len(set(html.ids)) and not set(html.refs)-set(html.ids)
    decisions=rows(primary/'items.jsonl');assert len(decisions)==289
    assert Counter(html.docs)==Counter(x['text'] for x in decisions)
    ref={};old={(x['typ'],x['i'],x['text']):(x['code'],x['reason']) for x in rows(A/'score01/items.jsonl')}
    refs={}
    for x in decisions:
        k=x['typ'],x['i'],x['text']
        v=(x['code'],x['reason'])
        assert refs.setdefault(k,v)==v
        if k in old:assert old[k]==v and x['reused']
        else:assert not x['reused']
        assert x['ok']==(x['code'] in ('O','O+')) and x['use']==(x['code']=='O+')
        for code,key in zip('HAUMDX?',['history','assume','no_step','math','direct','missing','unclear']):
            assert x[key]==(code in x['code'])
        ref[x['typ'],x['i'],x['arm']]=x
    assert len(ref)==289
    checks={}
    for key in ('dev','extra','train'):
        students=rows(b/'fit01_in'/f'{key}.jsonl')
        for arm,summary in sc['panels'][key].items():
            add_ids=[];drop_ids=[];ok=0
            for t,v in zip(students,rows(d/(arm+'_'+key+'.jsonl')),strict=True):
                i=t['i'];x=ref[key,i,arm]
                assert t['id']==v['id'] and v['prompt']==t['prompt'] and x['text']==v['content']
                assert x['limit']==(len(v['tokens'])==192)
                sign=ref[key,i,'refresh']['ok']-x['ok']
                if sign>0:add_ids.append(i)
                if sign<0:drop_ids.append(i)
                ok+=x['ok']
            n=len(add_ids)+len(drop_ids);small=min(len(add_ids),len(drop_ids))
            prob=sum(math.comb(n,j) for j in range(n+1) if min(j,n-j)<=small)/2**n
            assert summary['pairs']['ok']==dict(plus=sorted(add_ids),minus=sorted(drop_ids),p=prob)
            assert summary['ok']==ok and summary['n']==len(students)
            checks[key+'_'+arm]=dict(ok=ok,p=prob,n=len(students))
    out=dict(raw=len(ref),unique=len(refs),checked_pairs=checks,view_size=len(html.docs),inputs=len(set(k[:2] for k in ref)),api=0)
    print(out['raw'],out['unique'],out['view_size'],out['inputs']);write(o/'check.json',out)
if __name__=='__main__':run(Path(sys.argv[1]))
