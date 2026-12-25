"""Local gold-preserving edits. Training is intentionally not an entry point."""
from ..clean420 import BASE, R, read, rows, lines, dump, textsha, sha, source, Path, re, json
PAN=BASE/'pedagogical_planning/structure128_20261220_r1/data01/panel.json'
FIXED=R/'final02'
PIN="d97e0b355f680d0711e4e94478d2a3e16573496cb65659831309971881f5ad79"
D = BASE / 'minimal420_20261222_r1'
V = list(rows(FIXED/'evidence.jsonl'))
X = list(rows(FIXED/'changes.jsonl'))
Q = {q['qid']:q for q in rows(FIXED/'questions.jsonl')}
S = source()
FIT = read(PAN)['fit']
assert __debug__ and len(S)==len(V)==len(X)==420 and len(set(FIT))==len(FIT)==128
assert set(FIT)<=set(r['id'] for r in S)
assert sha(FIXED/'candidate.jsonl')==PIN
for f in ('evidence.jsonl','questions.jsonl','changes.jsonl','account.json'):
    assert sha(FIXED/f)==read(FIXED/'release.json')['artifacts'][f]
for i,(s,v,x) in enumerate(zip(S,V,X),1):
    assert (i,s['id'],s['content'])==(v['i'],v['id'],x['raw'])==(x['i'],x['id'],x['raw'])
def parts(t):
    return [s for s in re.findall(r'[^。！？；\n]*[。！？；\n]+|[^。！？；\n]+$',t) if s]
def show(a,b):
    for i in range(a,b+1):
        v=V[i-1];x=X[i-1];q=Q[v['qid']]
        print(i, v['qid'], q['slots'],q['avoid'],v['source_notes'])
        print('旧',*(t['id']+('对' if t['correct'] else '错')+t['record'].splitlines()[1][:55].replace('$','') for t in v['events'] if t['id']!=v['qid']))
        print('短',x['final'])
        print(''.join(f'〈{j}〉'+s.replace('\n','↵') for j,s in enumerate(parts(x['raw']),1)))
def expand(i,expr):
    x=X[i-1]; p=parts(x['raw'])
    def match(m):
        t=m[1]
        if t=='短':return x['final']
        if re.fullmatch(r'\d+(-\d*)?',t):
            a,_,b=t.partition('-')
            end=int(b or (len(p) if _ else a))
            assert 1<=int(a)<=end<=len(p),(i,t)
            return ''.join(p[int(a)-1:end])
        raise ValueError((i,t))
    s=re.sub('〈(.*?)〉',match,expr.replace('↵','\n').replace('\\n','\n')).strip()
    assert s and not re.search(r'[\[\]〈〉]|题号|刚才|刚刚|<\||\|>|question_|image_',s),(i,s)
    return s
def edits():
    out={}
    for f in sorted((D/'edits').glob('*.txt')):
        for line in f.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():continue
            a,n,expr=line.split('|')
            i=int(a);v=V[i-1]
            ids=n.replace('，',',').split(',') if n.strip()!='-' else []
            assert i not in out or f.name.startswith('z'),(i,f)
            assert set(ids)<={t['id'] for t in v['events'] if t['id']!=v['qid']},(i,ids)
            out[i]=dict(i=i,refs=ids,content=expand(i,expr),file=f.name)
    return out
