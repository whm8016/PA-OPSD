"""Check the offline page and recovered labels against the blind sheet and the returned packets."""
from .score import *
from html.parser import HTMLParser
from html import escape
from collections import Counter
class Page(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=[];self.links=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='details' and 'id' in a:self.ids.append(a['id'])
        if tag=='a' and a.get('href','').startswith('#r'):self.links.append(a['href'][1:])
def run(o):
    o.mkdir();b=o.parent
    a=read(b/'score01/results.json')
    assert a['marks']==digest(b/'lesson_marks.json')
    page=(b/'view01/逐题核对.html').read_text(encoding='utf8')
    verify=Page();verify.feed(page)
    docs=rows(b/'score01/items.jsonl')
    assert set(verify.ids)==set(verify.links)=={'r'+str(x['i']) for x in docs} and len(verify.ids)==len(verify.links)==36
    pos={(x['arm'],x['i']):x for x in docs}
    panel=rows(b/'trial01_in/panel.jsonl')
    sheet=read(b/'lesson_marks.json')
    assert len(docs)==216 and len(sheet)==len(set((x['i'],x['text']) for x in docs))
    for tag in ARMS:
        expected=rows(b/f'trial01/result/{tag}.jsonl')
        for u,v in zip(panel,expected,strict=True):
            x=pos[tag,u['i']]
            assert u['id']==v['id'] and x['text']==v['content']
            assert [x['code'],x['reason']]==sheet[str(x['j'])]
            assert escape(x['text']) in page and escape(x['reason']) in page
    for x in rows(b/'trial01/result/notes.jsonl'):assert escape(x['text']) in page
    for name,xs in [('screen',panel[:24]),('confirm',panel[24:]),('all',panel)]:
        for tag in ARMS:
            got=a['cells'][name][tag]
            diff=Counter(int(pos['split',t['i']]['code'].startswith('O'))-int(pos[tag,t['i']]['code'].startswith('O')) for t in xs)
            assert (diff[1],diff[-1])==(len(got['split_gain']),len(got['split_loss']))
    result=dict(page=digest(b/'view01/逐题核对.html'),n=len(docs),unique=len(sheet),passed=True)
    print(result);write(o/'ok.json',result)
if __name__=='__main__':run(Path(sys.argv[1]))
