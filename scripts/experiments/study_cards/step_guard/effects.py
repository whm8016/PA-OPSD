"""Post hoc accounting: does the E/P subset explain Content changes?"""
from .transfer import BASE,save,verify,read,sha,sys,Path,cluster,bounds,np,load

def summarize(rows,coef):
    v=np.array([bounds(r,coef) for r in rows])[:,:,4]
    return dict(n=len(rows),total=v.sum(0).tolist(),mean=v.mean(0).tolist(),
                outer=[cluster(rows,v[:,i])['ci'][i] for i in (0,1)])
def run(out,src):
    out.mkdir()
    verify(src)
    review=read(src/'review.jsonl')
    exams=[z for z in review if set(z.get('tags',[]))=={'P','E'}]
    new=[r for r in exams if r['mode']!='old']
    def utility(r,k):
        if k in r['scores'] and r['scores'][k][0]==r['scores'][k][1]:return .5
        return int(r['tags'][r['choice'][k]]=='P')
    ans={'new_signals':{k:cluster(new,[utility(r,'last')-utility(r,k) for r in new]) for k in
          ['joint','sft','short','main','minimum','keep']}}
    pool=[]
    for m in ('old','hint'):
        part=read(src/(m+'.jsonl'))
        here=[r for r in review if r['mode']==m]
        ep=[];rest=[]
        for z,r in zip(here,part,strict=True):
            assert z['id']==r['id']
            if set(z.get('tags',[]))=={'P','E'}:
                ep.append(r)
                for k,a in zip(z['tags'],('joint','sft'),strict=True):r['source'][k]=r['source'][a]
            else:rest.append(r)
        pool+=ep
        ans[m]=dict(P_E=summarize(ep,{'P':1,'E':-1}),separated=summarize(ep,{'last':1,'joint':-1}),
                    remaining=summarize(rest,{'last':1,'joint':-1}))
        assert np.allclose(np.add(ans[m]['separated']['total'],ans[m]['remaining']['total'])/140,
                    load(src/'results.json')['content'][m]['last']['vs']['joint']['full']['bounds'])
    ans['combined']=summarize(pool,{'P':1,'E':-1})
    save(out/'report.json',dict(code=sha(Path(__file__)),source=sha(src/'done.json'),api=0,**ans))
    print(ans['combined'])
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1],BASE/sys.argv[2])
