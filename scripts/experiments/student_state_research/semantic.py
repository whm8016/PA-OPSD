"""Read only the publisher's question content embeddings. Fit linear projection on past training items."""
from common import *
from panel import Panel
from sklearn.decomposition import PCA
EMB=ROOT/'data/xes3g5m/official/XES3G5M/metadata/embeddings/qid2content_emb.json'
def run(out,lock='lock01'):
    p=Panel(lock,labels=False)
    sign(out,[EMB,p.lock/'events.jsonl',p.lock/'bank.jsonl',DOC/'行为语义对照.md'])
    data=read(EMB)
    assert set(data)==set(map(str,range(7652)))
    # Public questions only. The full static vocabulary never enters PCA fitting.
    raw=np.zeros((7652,768),np.float32)
    for q in p.bank:raw[q]=data[str(q)]
    del data
    assert np.all(np.isfinite(raw))
    qc=[]
    for f in range(6):
        fit,test=p.masks(f)
        for month in MONTHS:
            start=np.datetime64(month,'s').astype(int)
            tr=np.flatnonzero(fit&p.observed&(p.t<start));q=np.unique(p.q[tr])
            x=raw[q]
            model=PCA(n_components=32,random_state=SEED,svd_solver='randomized').fit(x)
            z=model.transform(raw)/np.maximum(np.sqrt(model.explained_variance_),1.e-4)
            z=np.clip(z,-5.,5.).astype(np.float32)
            assert np.isfinite(z).all()
            np.savez_compressed(out/f'{f}_{month}.npz',z=z,ids=q,mean=model.mean_,projection=model.components_,variance=model.explained_variance_)
            qc.append(dict(f=f,month=month,latest=p.t[tr].max(),cutoff=start,items=len(q),explained=float(model.explained_variance_ratio_.sum())))
    lines(out/'samples.jsonl',qc);print('content projections',len(qc),qc[-1])
