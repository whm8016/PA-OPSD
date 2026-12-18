"""Post-hoc, denominators and question clusters defined before inspecting results here."""
from .score import *
from html.parser import HTMLParser
class Check(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags=Counter()
    def handle_starttag(self,tag,attrs):self.tags[tag]+=1
def run(out,verify):
    out.mkdir()
    root=out.parent;tr=rows(root/'panel01/dev.jsonl')
    records=rows(root/'score01/per_item.jsonl')
    sets=defaultdict(lambda:defaultdict(dict))
    for v in records:
        if v['panel']!='dev':continue
        i=v['i']
        cur,yes,no=facts(tr[i-1])
        assert cur==v['q']
        for k,test in [('eligible',yes|no),('excluding3816',cur!='3816'),('without_prior_group','old' not in v['sets']),('all',True)]:
            if test:sets[k][i][v['arm']]=v
    z={}
    for name,g in sets.items():
        counts={a:sum(t[a]['joint'] for t in g.values()) for a in ARMS}
        by={a:contrast(g,'live',a) for a in ARMS if a!='live'}
        print(name,len(g),counts)
        z[name]=dict(n=len(g),counts=counts,by=by)
    for name in ARMS:
        ids={x['i'] for x in read(root/'blind01/links.json') if x['arm']==name and x['panel']=='dev' and not x['first']}
        print(name,'first_failed',sorted(ids))
    check=Check()
    check.feed((root/'view01/五组原稿.html').read_text('utf8'))
    assert check.tags['details']==79 and check.tags['article']==395
    assert read(root/verify/'summary.json')['history']==526
    write(out/'extra.json',z)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
