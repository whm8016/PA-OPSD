"""What is caused by blocking display? Descriptive post-generation restrictions only."""
from .common import *
from .structure_report import mark
from .binding import fence
PLAN=NEW/'截断敏感性补记.md'
def detail(x):
    v=mark(x);a=x['label'];screen=fence(x['math'],x['math_end'])
    assert screen==x['guard'] and ((not x['math_end'])==(screen=='truncated'))
    maybe=(not x['math_end'] and a['action'] in (v['action'],'N') and a['math']!='E' and
       not (a['repeat'] or a['leak'] or a['trace']) and fence(x['math'],True) in ('empty','keep'))
    return dict(**v,screen=screen,done=int(x['math_end']),nout=x['nout'],guard_if_complete=fence(x['math'],True),
           optimistic=v['pass_main']+int(maybe),unfiltered=mark(dict(x,guard='keep'))['pass_main'])
def summarize(g):
    return dict(n=len(g),screen=Counter(t['screen'] for t in g),leak=sum(t['leak'] for t in g),
                mean_tokens=(sum(t['nout'] for t in g)/len(g) if g else None),empty=sum(t['guard_if_complete']=='empty' for t in g),
                **{k:sum(t[k] for t in g) for k in ['done','M','E','Z','U','pass_main','unfiltered','optimistic','trace']},
                flagged_trace=Counter('blocked' if t['screen']!='keep' else 'shown' for t in g if t['trace']),
                blocked_personal_no_trace=sum(t['screen']=='historical_or_personal' and not t['trace'] for t in g))
def contrast(group):
    a=[x for x,y in group];b=[y for x,y in group]
    n=len(group);pairs=Counter(('done' if x['done'] else 'cut')+'_'+('done' if y['done'] else 'cut') for x,y in group)
    lo=sum(x['pass_main']-y['optimistic'] for x,y in group)
    hi=sum(x['optimistic']-y['pass_main'] for x,y in group)
    main=sum(x['pass_main']-y['pass_main'] for x,y in group)
    assert lo<=main<=hi
    def group_stats(seq):
        return dict(n=len(seq),structure=summarize([x for x,y in seq]),neutral=summarize([y for x,y in seq]))
    return dict(n=n,pairs=pairs,possible=[lo,hi],main=main,all=group_stats(group),
                both_done=group_stats([(x,y) for x,y in group if x['done'] and y['done']]),
                both_visible=group_stats([(x,y) for x,y in group if x['kept'] and y['kept']]))
def run(out,analysis):
    meta=load(pin(analysis,root=NEW))
    g=rows(pin(meta['revealed'],'samples.jsonl',NEW))
    groups={}
    for x in g:
        z=detail(x);z.pop('u')
        key=z['q'],z['action'],z['arm']
        assert groups.setdefault(key,z)==z
    assert len(groups)==112
    dump(out/'samples.jsonl',groups.values())
    counts=load(pin(analysis,'groups.json',NEW))['all']['AH']['counts']
    per_arm={b:summarize([x for (q,a,k),x in groups.items() if k==b]) for b in counts}
    for b,m in counts.items():assert all(per_arm[b][k]==m[k] for k in ['n','pass_main','M','E','Z','U'])
    pairs={a:contrast([(x,groups[q,b,'neutral']) for (q,b,c),x in groups.items() if c=='structure' and b in a]) for a in ['AH','A','H']}
    write(out/'groups.json',dict(arms=per_arm,pairs=pairs))
    write(out/'verified.json',dict(n=112,arms=4,analysis=analysis,plan=sha(PLAN),api=0,updates=0))
    for b,r in per_arm.items():print(b,r['screen'],r['pass_main'],r['optimistic'],r['unfiltered'])
    print(pairs['AH']['pairs'],pairs['AH']['possible'])
