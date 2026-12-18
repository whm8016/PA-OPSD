"""By-item aggregation, including the magnitude-matched control."""
from pathlib import Path
from statistics import mean
import sys
from ..tutor_handoff.pack import rows,dump,load,digest
from ..tutor_replay.joint_eval import paired

def run(src,out):
    out.mkdir()
    assert all(digest(src/k)==h for k,h in load(src/'done.json')['files'].items())
    a=rows(src/'values.jsonl');b=rows(src/'effects.jsonl')
    result={};cols=['low','bias','joint','wording','original','first','moved','correct_delta','against_wording','against_original','scale']
    for k in sorted({x['arm'] for x in a}):
        z=[x for x in a if x['arm']==k]
        r=[x for x in b if x['arm']==k]
        assert len(z)==1075 and len(r)==215
        q=[next(x['q'] for x in z if x['j']==j) for j in range(43)]
        stats={};vectors={}
        for name in ['base','full','centered','bias','scaled']:
            tmp=[x for x in z if x['mode']==name]
            groups=[[v for v in tmp if v['j']==i] for i in range(43)]
            assert all(len(g)==5 for g in groups)
            vals=vectors[name]={field:[mean(x[field] for x in g) for g in groups] for field in cols}
            stats[name]={f:mean(l) for f,l in vals.items()}
        diffs={n:{c:paired(q,[i-j for i,j in zip(vectors['centered'][c],vectors[n][c])]) for c in ['low','bias','joint','wording','original','first','moved']} for n in ['scaled','full','base']}
        parts={f:{name:mean(x['fields'][f][name] for x in r) for name in ['bias','other','full']} for f in ['low','bias','against_wording','against_original','correct_delta']}
        nums={c:sum(x[c] for x in r) for c in ['changed','same_bias','same_centered']}
        result[k]=dict(values=stats,centered_minus=diffs,contrib=parts,events=nums)
        print(k,nums,round(stats['full']['scale'],4),*[round(s['low'],4) for s in stats.values()])
    dump(out/'results.json',dict(source=digest(src/'done.json'),entry=digest(Path(__file__)),arms=result))
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root/sys.argv[3],root/sys.argv[2])
