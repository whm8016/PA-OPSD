"""Reproduce the archived solver interruption on sign flip number 37."""
from .validate import *
def run(out):
    out.mkdir()
    z,h,r,_=features(BASE/'encode01/train')
    dx=differences(h)
    _,u=np.linalg.qr(dx.reshape(86,-1).T,mode='reduced')
    s=np.array(read(BASE/'validate02/permutations.jsonl')[36]['sign'])
    x=u.T.reshape(43,2,86)*s[:,None,None]
    parts=folds([a['q'] for a in z[::3]])
    issues=[]
    for lam in GRID:
        for j,part in enumerate(parts):
            rows=x[~part].reshape(-1,86)
            result=minimize(objective,np.zeros(86),args=(rows,lam),method='L-BFGS-B',jac=True,
                options={'gtol':1e-9,'ftol':1e-14,'maxiter':500,'maxls':40})
            if result.success:continue
            fixed,_=newton_projected(rows,lam)
            v,g=objective(fixed,rows,lam)
            issues.append(dict(lam=lam,fold=j,message=str(result.message),norm=float(np.linalg.norm(result.jac)),
                               steps=int(result.nit),fixed_norm=float(np.linalg.norm(g)),loss_delta=float(v-result.fun)))
    save(out/'results.json',dict(issues=issues,src=sha(BASE/'validate01.err'),revision=sha(Path(__file__))))
    print(issues)
if __name__=='__main__':run(BASE/sys.argv[1])
